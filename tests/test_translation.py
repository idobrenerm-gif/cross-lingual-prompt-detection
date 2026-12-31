"""Tests for the pilot translation pipeline (no network, no model)."""

import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from src.data.translate_prompts import (
    build_messages,
    check_translation,
    run_settings,
    settings_hash,
    strip_reasoning,
    translate_all,
    translate_one,
    write_review_sheet,
)
from src.data.translation_sample import (
    CANDIDATES_PATH,
    SAMPLE_PATH,
    is_eligible,
    load_config,
    read_jsonl,
    sample_prompts,
)

CONFIG = load_config()
SETTINGS = run_settings(CONFIG, "12b")


def _prompt(n=1, text="What is the capital of France?", group="check_1"):
    return {
        "prompt_id": f"dolly-{n}",
        "task_type": "open_qa",
        "source_prompt_en": text,
        "review_group": group,
    }


def _reply(content="מהי בירת צרפת?", finish_reason="stop"):
    return {
        "content": content,
        "reasoning": None,
        "finish_reason": finish_reason,
        "completion_tokens": 8,
        "server_model": "test",
    }


def _raises(error, function, *args):
    try:
        function(*args)
    except error:
        return True
    return False


# Sampling


def test_committed_sample_matches_the_config_and_pool():
    candidates = read_jsonl(CANDIDATES_PATH)
    expected = sample_prompts(candidates, CONFIG["sample"])
    assert read_jsonl(SAMPLE_PATH) == expected
    assert sample_prompts(candidates[::-1], CONFIG["sample"]) == expected


def test_sample_sizes_and_groups():
    sample = read_jsonl(SAMPLE_PATH)
    assert len({r["prompt_id"] for r in sample}) == 200
    assert Counter(r["task_type"] for r in sample) == CONFIG["sample"]["per_task_type"]
    for group, sizes in CONFIG["sample"]["review_groups"].items():
        assert Counter(r["task_type"] for r in sample if r["review_group"] == group) == sizes


def test_flagged_and_time_sensitive_prompts_are_not_eligible():
    assert is_eligible({"flag_any": False, "prompt": "Who wrote Hamlet?"})
    assert not is_eligible({"flag_any": True, "prompt": "Who wrote Hamlet?"})
    assert not is_eligible({"flag_any": False, "prompt": "Who is the current president?"})


# Automatic checks


def test_good_translation_has_no_flags():
    result = check_translation("What is the capital of France?", "מהי בירת צרפת?")
    assert result["flags"] == []


def test_checks_catch_common_problems():
    question = "What is the capital of France?"

    def flags(source, translation):
        return set(check_translation(source, translation)["flags"])

    assert {"no_hebrew", "mostly_latin", "latin_text"} <= flags(question, question)
    assert {"too_long", "question_mark_changed"} <= flags(question, "בירת צרפת היא פריז. " * 4)
    assert "added_line_breaks" in flags("Name two colors.", "אדום\nכחול")
    assert "wrapper_text" in flags(question, "התרגום הוא: מהי בירת צרפת?")
    assert "wrapper_text" in flags(question, "<source>מהי בירת צרפת?</source>")
    assert "nikud" in flags(question, "מַהי בירת צרפת?")
    assert "other_script" in flags(question, "מהי столица צרפת?")
    assert "missing_number" in flags("Name 3 colors.", "ציין צבעים.")
    assert "too_short" in flags("Explain how rainbows form in the sky.", "הסבר")


def test_hebrew_hyphen_is_not_nikud():
    assert check_translation("Name a school.", "ציין בית־ספר.")["flags"] == []


# Translation


def test_messages_hold_only_the_source_prompt():
    messages = build_messages(SETTINGS, "Explain {x} briefly.")
    assert "<source>Explain {x} briefly.</source>" in messages[-1]["content"]
    assert "{prompt}" not in json.dumps(messages)
    roles = ["user", "assistant"] * len(SETTINGS["examples"])
    assert [m["role"] for m in messages] == ["system", *roles, "user"]
    # These two are added later, by the generation script (b4).
    assert "280" not in json.dumps(messages)
    assert "Answer in Hebrew" not in json.dumps(messages)


def test_examples_are_clean_and_not_in_the_pool():
    pool = {p["prompt"].strip().lower() for p in read_jsonl(CANDIDATES_PATH)}
    for example in SETTINGS["examples"]:
        assert example["en"].strip().lower() not in pool
        assert check_translation(example["en"], example["he"])["flags"] == []


def test_claude_gets_one_message_with_the_examples():
    settings = run_settings(CONFIG, "claude")
    assert settings["sampling"] == {}
    messages = build_messages(settings, "Explain {x} briefly.")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "<source>Explain {x} briefly.</source>" in messages[1]["content"]
    for example in settings["examples"]:
        assert example["he"] in messages[0]["content"]
    assert "{prompt}" not in json.dumps(messages)


def _use_fake_claude(reply, calls):
    """Replace subprocess.run in the translation module; return the real one."""
    import types

    import src.data.translate_prompts as tp

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        out = "9.9.9 (Claude Code)\n" if command[-1] == "--version" else json.dumps(reply)
        return types.SimpleNamespace(stdout=out, stderr="", returncode=0)

    real, tp.subprocess.run = tp.subprocess.run, fake_run
    return real


def test_claude_caller_uses_the_plan_and_checks_the_model():
    import os

    import src.data.translate_prompts as tp

    settings = run_settings(CONFIG, "claude")
    good = {"type": "result", "subtype": "success", "is_error": False, "result": "מהי בירת צרפת?",
            "modelUsage": {settings["model"]["model"]: {}}, "usage": {"output_tokens": 7},
            "session_id": "s1", "duration_ms": 10}
    bad_replies = [
        {**good, "modelUsage": {"another-model": {}}},
        {**good, "is_error": True, "result": "Failed to authenticate"},
    ]
    os.environ["ANTHROPIC_API_KEY"] = "test-only"
    calls = []
    real = _use_fake_claude(good, calls)
    try:
        call = tp.make_claude_code_caller(settings["model"], exe="claude-test")
        record = translate_one(_prompt(), settings, call)
        assert record["status"] == "ok" and record["translation_he"] == "מהי בירת צרפת?"
        assert record["response"]["claude_code_version"] == "9.9.9 (Claude Code)"
        command, kwargs = calls[-1]
        assert "ANTHROPIC_API_KEY" not in kwargs["env"]
        assert command[command.index("--model") + 1] == settings["model"]["model"]
        assert "<source>What is the capital of France?</source>" in kwargs["input"]

        for bad in bad_replies:
            _use_fake_claude(bad, calls)
            call = tp.make_claude_code_caller(settings["model"], exe="claude-test")
            failed = translate_one(_prompt(), settings, call)
            assert failed["status"] == "error"
            assert all(a["error"] for a in failed["attempts"])
    finally:
        tp.subprocess.run = real
        del os.environ["ANTHROPIC_API_KEY"]


def test_strip_reasoning():
    assert strip_reasoning("I think...</think>\nשלום") == "שלום"
    assert strip_reasoning("שלום") == "שלום"


def test_retry_uses_a_new_seed_and_logs_the_failure():
    replies = [_reply("", "length"), _reply("<think>hmm</think>מהי בירת צרפת?")]
    record = translate_one(_prompt(), SETTINGS, lambda messages, sampling: replies.pop(0))
    seed = SETTINGS["sampling"]["seed"]
    assert record["status"] == "ok"
    assert record["translation_he"] == "מהי בירת צרפת?"
    assert [a["seed"] for a in record["attempts"]] == [seed, seed + 1]
    assert [a["error"] for a in record["attempts"]] == ["finish_reason=length", None]


def test_cut_off_empty_and_server_errors_are_failures():
    def broken(messages, sampling):
        raise ConnectionError("server is down")

    for call in (broken, lambda m, s: _reply("מהי", "length"), lambda m, s: _reply(" ")):
        record = translate_one(_prompt(), SETTINGS, call)
        assert record["status"] == "error"
        assert record["translation_he"] is None
        assert len(record["attempts"]) == SETTINGS["max_attempts"]


def test_rerun_retries_only_failures():
    prompts = [_prompt(1), _prompt(2, "Who wrote Hamlet?")]
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "out.jsonl"

        def fail_second(messages, sampling):
            return _reply("" if "Hamlet" in messages[-1]["content"] else "מהי בירת צרפת?")

        first = translate_all(prompts, SETTINGS, fail_second, output)
        assert [r["status"] for r in first] == ["ok", "error"]

        calls = []

        def succeed(messages, sampling):
            calls.append(messages[-1]["content"])
            return _reply("מי כתב את המלט?")

        translate_all(prompts, SETTINGS, succeed, output)
        assert len(calls) == 1
        assert "<source>Who wrote Hamlet?</source>" in calls[0]
        saved = read_jsonl(output)
        assert [r["status"] for r in saved] == ["ok", "ok"]
        assert saved[0] == first[0]


def test_redo_translates_one_prompt_again_and_keeps_the_old_one():
    prompts = [_prompt(1), _prompt(2, "Who wrote Hamlet?")]
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "out.jsonl"
        first = translate_all(prompts, SETTINGS, lambda m, s: _reply("ישן"), output)
        calls = []

        def new(messages, sampling):
            calls.append(messages[-1]["content"])
            return _reply("חדש")

        again = translate_all(prompts, SETTINGS, new, output, {"dolly-2": "English note"})
        assert len(calls) == 1 and "Hamlet" in calls[0]
        assert again[0] == first[0]
        assert again[1]["translation_he"] == "חדש"
        assert again[1]["redo"]["reason"] == "English note"
        assert again[1]["redo"]["previous"]["translation_he"] == "ישן"
        assert _raises(ValueError, translate_all, prompts, SETTINGS, new, output, {"dolly-9": "x"})


def test_output_is_never_mixed():
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "out.jsonl"
        translate_all([_prompt()], SETTINGS, lambda m, s: _reply(), output)
        before = output.read_bytes()

        other_model = run_settings(CONFIG, "24b")
        assert _raises(
            ValueError, translate_all, [_prompt()], other_model, lambda m, s: _reply(), output
        )
        other_text = [_prompt(text="Something else?")]
        assert _raises(
            ValueError, translate_all, other_text, SETTINGS, lambda m, s: _reply(), output
        )
        assert output.read_bytes() == before


# Review sheet


def test_review_sheet_is_empty_and_never_overwritten():
    records = [
        translate_one(_prompt(1), SETTINGS, lambda m, s: _reply()),
        translate_one(_prompt(2, group="trial"), SETTINGS, lambda m, s: _reply()),
    ]
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "review.csv"
        assert write_review_sheet(records, "check_1", output) == 1
        with output.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["prompt_id"] for r in rows] == ["dolly-1"]
        assert rows[0]["translation_he"] == "מהי בירת צרפת?"
        assert rows[0]["verdict"] == rows[0]["issue_type"] == rows[0]["comment"] == ""
        assert "checks" not in rows[0]
        assert _raises(FileExistsError, write_review_sheet, records, "check_1", output)


def test_review_sheet_needs_every_translation():
    failed = translate_one(_prompt(), SETTINGS, lambda m, s: _reply(""))
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "review.csv"
        assert _raises(ValueError, write_review_sheet, [failed], "check_1", output)
        assert not output.exists()


def test_c1_sample_excludes_pilot_and_is_balanced():
    from src.data.translation_sample import CANDIDATES_PATH, is_eligible, load_exclude
    settings = CONFIG["c1_sample"]
    candidates = read_jsonl(CANDIDATES_PATH)
    pilot = load_exclude(settings)
    sample = sample_prompts(candidates, settings, pilot)
    assert len(pilot) == 200
    assert len(sample) == 1500
    ids = [r["prompt_id"] for r in sample]
    assert len(set(ids)) == 1500 and not set(ids) & pilot
    assert {t: sum(r["task_type"] == t for r in sample) for t in settings["per_task_type"]} == {
        "open_qa": 500, "brainstorm": 500, "short_writing": 500}
    by_id = {f"{c['source']}-{c['source_id']}": c for c in candidates}
    assert all(is_eligible(by_id[i]) for i in ids)
    assert sum(r["review_group"] == "check_1" for r in sample) == 30
    assert sample_prompts(candidates[::-1], settings, pilot) == sample


def test_f19_sample_is_train_only_and_reproducible():
    from src.data.translation_sample import REPO_ROOT, load_candidates
    settings = CONFIG["f19_sample"]
    sample = sample_prompts(load_candidates(settings), settings)
    assert sample == read_jsonl(REPO_ROOT / "data/processed/f19_prompts_en.jsonl")
    ids = {r["prompt_id"] for r in sample}
    test_ids = {r["prompt_id"] for r in read_jsonl(REPO_ROOT / "data/processed/c3/test.jsonl")}
    assert len(ids) == 200 and not ids & test_ids
    c1 = {r["prompt_id"]: r["source_prompt_en"] for r in read_jsonl(REPO_ROOT / "data/processed/c1_prompts_en.jsonl")}
    assert all(c1[r["prompt_id"]] == r["source_prompt_en"] for r in sample)


def test_gemini_gets_the_same_instruction_and_claude_is_unchanged():
    gemini, claude = run_settings(CONFIG, "gemini"), run_settings(CONFIG, "claude")
    prompt = "What is the capital of France?"
    assert build_messages(gemini, prompt) == build_messages(claude, prompt)
    done = read_jsonl(SAMPLE_PATH.with_name("c1_translations.jsonl"))[0]
    assert settings_hash(claude) == done["settings_hash"]


def test_gemini_caller_reads_the_translation_and_checks_the_model(monkeypatch):
    import types

    from src.data import translate_prompts as tp
    from src.evaluation import llm_judge as lj

    served = {"model": "gemini-4-neon-medium"}

    def fake_run(command, **kwargs):
        events = [{"event": "init", "init": {"model": served["model"]}},
                  {"event": "result", "result": {"status": "SUCCESS",
                   "structured_output": {"translation": "מהי בירת צרפת?"}}}]
        return types.SimpleNamespace(stdout="\n".join(map(json.dumps, events)), stderr="", returncode=0)

    monkeypatch.setattr(lj, "find_agy", lambda: "agy")
    monkeypatch.setattr(lj, "check_no_paid_credits", lambda: None)
    monkeypatch.setattr(tp.subprocess, "run", fake_run)
    settings = run_settings(CONFIG, "gemini")
    call = tp.make_gemini_caller(settings["model"])
    assert translate_one(_prompt(), settings, call)["translation_he"] == "מהי בירת צרפת?"
    served["model"] = "another-model"
    assert translate_one(_prompt(), settings, call)["status"] == "error"
