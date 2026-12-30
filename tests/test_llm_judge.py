"""Tests for the LLM judge (f3). No model is called."""
import json

import pytest

from src.evaluation import llm_judge as lj

CFG = lj.load_config(lj.REPO / "configs/llm_judge.yaml") | {"workers": 1, "attempts": 2}


@pytest.fixture(scope="module")
def train():
    return lj.bl.load(lj.C3 / "train.jsonl")


def events(score=70, status="SUCCESS", step="agent_response"):
    return "\n".join(json.dumps(e) for e in [
        {"event": "init", "init": {"model": CFG["model"]}},
        {"event": "step_update", "step_update": {"step_type": step}},
        {"event": "result", "result": {"status": status, "structured_output": {"score": score},
                                       "usage": {}, "duration_seconds": 1.0}}])


def test_examples_are_balanced_pairs_from_train(train):
    ex = lj.pick_examples(train, CFG["few_shot"]["seed"])
    assert len(ex) == 6 and all(r["split"] == "train" for r in ex)
    assert sum(r["condition"] == "en_suffix" for r in ex) == 3
    assert len({r["prompt_id"] for r in ex}) == 3
    assert len({r["task_type"] for r in ex}) == 3
    assert len({r["generator"] for r in ex}) == 2
    assert ex == lj.pick_examples(train, CFG["few_shot"]["seed"])


def test_prompt_shows_only_the_answer(train):
    ex = lj.pick_examples(train, CFG["few_shot"]["seed"])
    row = next(r for r in train if r["prompt_id"] not in {e["prompt_id"] for e in ex})
    zero, few = (lj.build_prompt(CFG, row["response"], e) for e in ([], ex))
    for p in (zero, few):
        assert row["response"] in p and row["prompt_text"] not in p
        assert "{examples}" not in p and "{text}" not in p
        assert row["generator"] not in p and row["condition"] not in p
    assert "Labeled examples" not in zero
    assert few.count("Origin: A") == few.count("Origin: B") == 3


def test_answer_with_a_placeholder_is_kept_as_is():
    assert "{examples} {label}" in lj.build_prompt(CFG, "{examples} {label}", [])


def test_settings_hash_depends_on_mode_and_model(train):
    ex = lj.pick_examples(train, 1)
    hashes = {lj.settings_hash(CFG, []), lj.settings_hash(CFG, ex),
              lj.settings_hash(CFG | {"model": "other"}, [])}
    assert len(hashes) == 3


def test_parse_events():
    assert lj.parse_events(events(0))["score"] == 0
    assert lj.parse_events(events(5, step="finish"))["score"] == 5
    for bad in (events(101), events(None), events(True), events(status="ERROR"),
                events(step="run_command"), ""):
        with pytest.raises(ValueError):
            lj.parse_events(bad)


def test_judge_resumes_and_records_failures(tmp_path):
    rows = [{"sample_id": str(i), "response": f"text {i}"} for i in range(3)]
    path, calls = tmp_path / "zero_shot.jsonl", []

    def call(prompt, broken=True):
        calls.append(prompt)
        if broken and "text 1" in prompt:
            raise ValueError("quota")
        return {"score": 60, "model": CFG["model"], "usage": {}, "seconds": 1.0}

    assert lj.judge(rows, [], CFG, path, call, sleep=lambda s: None) == 1
    assert len(calls) == 4  # two good answers, one tried twice
    assert lj.judge(rows, [], CFG, path, lambda p: call(p, False), sleep=lambda s: None) == 0
    assert len(calls) == 5  # only the failed answer again
    with pytest.raises(SystemExit):
        lj.read_ok(path, "other settings")


def test_judge_stops_when_every_call_fails(tmp_path):
    rows = [{"sample_id": str(i), "response": "x"} for i in range(20)]

    def call(prompt):
        raise ValueError("quota")

    assert lj.judge(rows, [], CFG, tmp_path / "z.jsonl", call,
                    sleep=lambda s: None) == lj.MAX_CONSECUTIVE_FAILURES


def test_workdir_must_be_outside_the_repo():
    with pytest.raises(SystemExit):
        lj.prepare_workdir(CFG, lj.REPO / "results")


def test_selection_excludes_example_prompts(train):
    ex = {r["prompt_id"] for r in lj.pick_examples(train, CFG["few_shot"]["seed"])}
    rows = lj.select_rows(train, 5, ex, 1)
    assert len(rows) == 20 and not ex & {r["prompt_id"] for r in rows}


def test_report_on_test_with_fake_scores(tmp_path, monkeypatch, train):
    """A judge that copies the d4 joint scores must get the d4 AUC; ids must align."""
    rows = lj.select_rows(lj.bl.load(lj.C3 / "test.jsonl"), None, set(), 1)
    d4 = {p["sample_id"]: p["score_en_suffix"]
          for p in lj.bl.load(lj.PRED / "d4_dictabert_joint_test.jsonl")}
    ex = lj.pick_examples(train, CFG["few_shot"]["seed"])
    monkeypatch.setattr(lj, "LOGS", tmp_path)
    monkeypatch.setattr(lj, "write_predictions", lambda *a: None)
    usage = {"input_tokens": 1, "output_tokens": 1, "thinking_tokens": 1}
    for mode in lj.MODES:
        h = lj.settings_hash(CFG, ex if mode == "few_shot" else [])
        (tmp_path / "x").mkdir(exist_ok=True)
        (tmp_path / "x" / f"{mode}.jsonl").write_text("\n".join(json.dumps(
            {"sample_id": r["sample_id"], "settings_hash": h, "status": "ok", "usage": usage, "seconds": 1,
             "score": d4[r["sample_id"]] * 100}) for r in rows), encoding="utf-8")
    monkeypatch.setattr(lj.pa, "N_BOOT", 50)
    rep = lj.report(rows, ex, CFG, "x", "test")
    d4_rep = json.loads((lj.REPO / "results/metrics/d4_dictabert.json").read_text(encoding="utf-8"))
    assert rep["results"]["joint"]["zero_shot"]["auc"] == d4_rep["results"]["joint"]["auc"]
    assert abs(rep["results"]["joint"]["zero_shot"]["vs"]["dictabert"]["diff"]) < 1e-3
    assert "Length-matched" in lj.to_markdown(rep)
