"""Tests for the generation script (task b4). No API calls: models are faked."""

import json

import pytest

from src.data import generate as g

TEMPLATE = {
    "length_instruction": {"en": "Keep the answer under 280 characters.",
                           "he": "שמור על התשובה מתחת ל-280 תווים."},
    "answer_in_hebrew_suffix": "Answer in Hebrew.",
    "answer_in_hebrew_suffix_he": "ענה בעברית.",
    "templates": {"he_prompt": "{prompt} {length_he} {suffix_he}",
                  "he_prompt_no_lang": "{prompt} {length_he}",
                  "en_suffix": "{prompt} {length_en} {suffix}"},
}


def make_config(**overrides):
    config = {
        "template": TEMPLATE,
        "replicates": 1,
        "max_attempts": 3,
        "retry_backoff_seconds": [0],
        "generators": {
            "fake": {"enabled": True, "provider": "azure_openai", "model": "fake-model",
                     "expected_model": "fake-model", "max_workers": 2,
                     "params": {"reasoning_effort": "medium"}},
        },
    }
    config.update(overrides)
    return config


ITEM = {"prompt_id": "p1", "task_type": "open_qa", "source": "dolly",
        "prompt_en": "Who wrote Hamlet", "prompt_he": "מי כתב את המלט?"}


def ok_result(text="שייקספיר כתב את המלט."):
    return {"text": text, "finish_reason": "stop", "returned_model": "fake-model",
            "usage": {"completion_tokens": 5}, "provider_meta": {}}


def scripted(*results):
    """A fake model that returns (or raises) the given results in order."""
    queue = list(results)

    def call(messages):
        result = queue.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    return call


def one(call, config=None):
    config = config or make_config()
    gen = config["generators"]["fake"]
    return g.generate_one(ITEM, "en_suffix", 0, "fake", gen, call, config,
                          "hash", {"run_name": "t"}, sleep=lambda s: None)


def test_final_punctuation():
    assert g.ensure_final_punctuation("Who wrote Hamlet") == "Who wrote Hamlet."
    assert g.ensure_final_punctuation("Who wrote Hamlet? ") == "Who wrote Hamlet?"
    assert g.ensure_final_punctuation("Name three birds!") == "Name three birds!"


def test_build_prompt_conditions():
    he = g.build_prompt(ITEM, "he_prompt", TEMPLATE)
    en = g.build_prompt(ITEM, "en_suffix", TEMPLATE)
    assert he == "מי כתב את המלט? שמור על התשובה מתחת ל-280 תווים. ענה בעברית."
    he_no_lang = g.build_prompt(ITEM, "he_prompt_no_lang", TEMPLATE)
    assert he_no_lang == "מי כתב את המלט? שמור על התשובה מתחת ל-280 תווים."
    assert en == "Who wrote Hamlet. Keep the answer under 280 characters. Answer in Hebrew."
    assert "Answer in Hebrew" not in he
    with pytest.raises(ValueError):
        g.build_prompt(ITEM, "other", TEMPLATE)


def test_build_prompt_keeps_braces():
    item = dict(ITEM, prompt_en="Fill in {x}")
    assert g.build_prompt(item, "en_suffix", TEMPLATE).startswith("Fill in {x}.")


def test_ok_record_has_reproducibility_fields():
    rec = one(scripted(ok_result()))
    assert rec["status"] == "ok"
    assert rec["sample_id"] == "p1__en_suffix__fake__r0"
    assert rec["label"] == "en_suffix"
    assert rec["messages"] == [{"role": "user", "content": rec["prompt_text"]}]
    assert rec["returned_model"] == "fake-model"
    assert rec["params"] == {"reasoning_effort": "medium"}
    assert rec["checks"]["hebrew_letters"] > 0
    assert len(rec["attempts"]) == 1 and rec["attempts"][0]["error"] is None


def test_empty_answer_is_retried():
    rec = one(scripted(ok_result(""), ok_result()))
    assert rec["status"] == "ok"
    assert [a["error"] for a in rec["attempts"]] == ["empty response", None]


def test_token_limit_is_retried_and_failed_text_kept():
    cut = dict(ok_result("חצי תשו"), finish_reason="length")
    rec = one(scripted(cut, ok_result()))
    assert rec["attempts"][0]["error"] == "finish_reason=length"
    assert rec["attempts"][0]["text"] == "חצי תשו"
    assert rec["status"] == "ok"


def test_all_attempts_fail():
    rec = one(scripted(RuntimeError("boom"), RuntimeError("boom"), ok_result("")))
    assert rec["status"] == "error"
    assert rec["response"] is None
    assert len(rec["attempts"]) == 3


def test_secret_is_masked_in_errors(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "sk-secret-123456")
    rec = one(scripted(*[RuntimeError("bad key sk-secret-123456")] * 3))
    assert all("sk-secret" not in a["error"] for a in rec["attempts"])


def test_pin_mismatch_stops():
    with pytest.raises(g.PinError):
        one(scripted(dict(ok_result(), returned_model="other-model")))


DAILY_429 = RuntimeError(
    "ClientError: 429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
    "generate_content_free_tier_requests, limit: 20, description: Generate content requests per day limit"
)


def test_daily_quota_stops_without_retrying():
    with pytest.raises(g.QuotaExhausted):
        one(scripted(DAILY_429, ok_result()))


def test_per_minute_429_is_retried():
    rec = one(scripted(RuntimeError("429 RESOURCE_EXHAUSTED: requests per minute"), ok_result()))
    assert rec["status"] == "ok" and len(rec["attempts"]) == 2


def test_run_stops_generator_on_daily_quota(tmp_path):
    inputs = write_inputs(tmp_path, n=5)
    calls = []

    def call(messages):
        calls.append(1)
        if len(calls) > 2:
            raise DAILY_429
        return ok_result()

    summary = g.run(inputs, "t", config=make_config(), output_root=tmp_path,
                    callers={"fake": call}, sleep=lambda s: None, workers=1)
    assert summary["fake"]["ok"] == 2 and "daily quota" in summary["fake"]["stopped"]
    assert len(calls) <= 4  # stopped long before the 10 samples
    assert len(g.latest_records(tmp_path / "t" / "fake.jsonl")) == 2


def test_requested_model_is_azure_deployment(monkeypatch):
    monkeypatch.setenv("MY_DEPLOYMENT", "my-gpt")
    config = make_config()
    gen = dict(config["generators"]["fake"], model=None, deployment_env="MY_DEPLOYMENT")
    rec = g.generate_one(ITEM, "he_prompt", 0, "fake", gen, scripted(ok_result()), config,
                         "hash", {}, sleep=lambda s: None)
    assert rec["requested_model"] == "my-gpt"


def test_settings_hash_changes_with_wording_and_params():
    config = make_config()
    gen = config["generators"]["fake"]
    base = g.settings_hash(gen, config)
    other_wording = make_config(template=dict(TEMPLATE, answer_in_hebrew_suffix="Respond in Hebrew."))
    assert g.settings_hash(gen, other_wording) != base
    assert g.settings_hash(dict(gen, params={"reasoning_effort": "low"}), config) != base
    assert g.settings_hash(dict(gen, max_workers=9), config) == base


def write_inputs(tmp_path, n=3):
    path = tmp_path / "inputs.jsonl"
    rows = [dict(ITEM, prompt_id=f"p{i}") for i in range(n)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def test_run_resume_retries_only_failures(tmp_path):
    inputs = write_inputs(tmp_path)
    config = make_config()
    calls = []

    def flaky(messages):
        calls.append(messages[0]["content"])
        if len(calls) <= 3:  # the first 3 calls fail
            raise RuntimeError("temporary")
        return ok_result()

    config["max_attempts"] = 1
    first = g.run(inputs, "t", config=config, output_root=tmp_path, callers={"fake": flaky},
                  sleep=lambda s: None, workers=1)
    assert first["fake"] == {"ok": 3, "error": 3}

    calls.clear()
    second = g.run(inputs, "t", config=config, output_root=tmp_path,
                   callers={"fake": scripted(*[ok_result()] * 3)}, sleep=lambda s: None, workers=1)
    assert second["fake"] == {"ok": 3, "error": 0}
    latest = g.latest_records(tmp_path / "t" / "fake.jsonl")
    assert len(latest) == 6 and all(r["status"] == "ok" for r in latest.values())

    third = g.run(inputs, "t", config=config, output_root=tmp_path, callers={"fake": scripted()})
    assert third["fake"] == {"ok": 6, "error": 0}


def test_run_refuses_to_mix_settings(tmp_path):
    inputs = write_inputs(tmp_path, n=1)
    config = make_config()
    g.run(inputs, "t", config=config, output_root=tmp_path,
          callers={"fake": scripted(ok_result(), ok_result())}, sleep=lambda s: None)
    config["generators"]["fake"]["params"] = {"reasoning_effort": "low"}
    with pytest.raises(SystemExit):
        g.run(inputs, "t", config=config, output_root=tmp_path, callers={"fake": scripted()})


def test_dry_run_calls_nothing(tmp_path):
    inputs = write_inputs(tmp_path, n=2)
    summary = g.run(inputs, "t", config=make_config(), output_root=tmp_path, dry_run=True,
                    callers={"fake": scripted()})
    assert summary["fake"] == {"to_generate": 4}
    assert not (tmp_path / "t").exists()


def test_invalid_inputs(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"prompt_id": "p", "prompt_en": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        g.run(path, "t", config=make_config(), output_root=tmp_path, dry_run=True)


def test_build_inputs_joins_and_skips(tmp_path):
    sample = tmp_path / "sample.jsonl"
    trans = tmp_path / "trans.jsonl"
    sample.write_text("".join(json.dumps(r) + "\n" for r in [
        {"prompt_id": "a", "source_prompt_en": "Hi?", "task_type": "open_qa"},
        {"prompt_id": "b", "source_prompt_en": "Bye?", "task_type": "brainstorm"},
        {"prompt_id": "c", "source_prompt_en": "Why?", "task_type": "open_qa"},
    ]), encoding="utf-8")
    trans.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [
        {"prompt_id": "a", "status": "ok", "translation_he": " היי? ", "settings_hash": "h",
         "settings": {"model_key": "24b"}},
        {"prompt_id": "b", "status": "error", "translation_he": None},
    ]), encoding="utf-8")
    rows = g.build_inputs(sample, trans, tmp_path / "out.jsonl")
    assert [r["prompt_id"] for r in rows] == ["a"]
    assert rows[0]["prompt_he"] == "היי?" and rows[0]["translation"]["model_key"] == "24b"


def test_real_config_loads():
    config = g.load_config()
    assert config["template"]["answer_in_hebrew_suffix"] == "Answer in Hebrew."
    enabled = [k for k, v in config["generators"].items() if v.get("enabled")]
    assert enabled == ["gpt-5-mini", "nemotron"]  # D-031


def test_template_file_matches_d024():
    import yaml
    t = yaml.safe_load(g.REPO_ROOT.joinpath("configs", "prompt_template.yaml").read_text(encoding="utf-8"))
    item = {"prompt_he": "מי כתב את המלט?", "prompt_en": "Who wrote Hamlet?"}
    assert g.build_prompt(item, "he_prompt", t).endswith("ענה בעברית.")
    assert g.build_prompt(item, "en_suffix", t).endswith("Answer in Hebrew.")
    assert "ענה" not in g.build_prompt(item, "he_prompt_no_lang", t)



def test_openai_compatible_caller_strips_think_block(monkeypatch):
    """The OpenAI-compatible provider (b7: Mistral, Groq) keeps only the answer."""
    import types

    import openai

    from src.data import generate

    class FakeCompletions:
        def create(self, model, messages, **params):
            msg = types.SimpleNamespace(content="<think>reasoning</think>\nתשובה קצרה.")
            choice = types.SimpleNamespace(message=msg, finish_reason="stop")
            return types.SimpleNamespace(choices=[choice], model="served-model-1", id="r1", usage=None)

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    monkeypatch.setenv("FAKE_KEY", "x")
    call = generate.build_caller({
        "provider": "openai_compatible", "base_url": "https://example.invalid/v1",
        "api_key_env": "FAKE_KEY", "model": "some-model", "params": {"max_tokens": 10},
    })
    out = call([{"role": "user", "content": "שאלה"}])
    assert out["text"] == "תשובה קצרה."
    assert out["returned_model"] == "served-model-1"
    assert out["provider_meta"]["think_block_removed"] is True


def test_access_errors_stop_the_generator():
    from src.data import generate

    assert generate.is_access_error(Exception("Error code: 402 - You need a subscription"))
    assert generate.is_access_error(Exception("Error code: 401 - invalid key"))
    assert not generate.is_access_error(Exception("Error code: 429 - rate limit"))


def test_think_block_regex_covers_gemma_thought_tags():
    from src.data import generate

    raw = "<thought>* plan in English\n* draft</thought>תשובה."
    assert generate.THINK_BLOCK.sub("", raw).strip() == "תשובה."


def test_run_rejects_unknown_condition(tmp_path):
    import pytest

    from src.data import generate

    inputs = tmp_path / "in.jsonl"
    inputs.write_text('{"prompt_id": "p1", "task_type": "open_qa", "prompt_en": "Hi?", "prompt_he": "היי?"}\n')
    with pytest.raises(SystemExit):
        generate.run(inputs=inputs, run_name="x", output_root=tmp_path, dry_run=True,
                     conditions=("no_such_condition",))


def test_start_template_only_moves_the_language_instruction():
    import yaml

    load = lambda name: yaml.safe_load((g.REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
    end, start = load("prompt_template.yaml"), load("prompt_template_start.yaml")
    item = {"prompt_en": "Who wrote Hamlet?", "prompt_he": "מי כתב את המלט?"}
    assert g.build_prompt(item, "en_suffix", start) == (
        "Answer in Hebrew. Who wrote Hamlet? Keep the answer under 280 characters.")
    assert g.build_prompt(item, "he_prompt", start) == "ענה בעברית. מי כתב את המלט? שמור על התשובה מתחת ל-280 תווים."
    for condition in g.CONDITIONS:
        assert sorted(g.build_prompt(item, condition, start).split()) == sorted(
            g.build_prompt(item, condition, end).split())
