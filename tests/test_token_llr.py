"""Tests for f17 with made-up data and a tiny random model (nothing is downloaded)."""
import json

import numpy as np
import pytest

from src.evaluation import prompt_aware as f12
from src.evaluation import token_llr as f17


def tiny():
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2)).eval()
    return (lambda t: {"input_ids": [ord(c) for c in t]}), model


def test_token_scores_are_one_per_answer_token_and_add_up_to_the_f12_total():
    tokenizer, model = tiny()
    pairs = [("prompt one", "answer"), ("a much longer second prompt", "a"), ("prompt one", "xyz")]
    tokens = f17.token_logprobs(pairs, tokenizer, model, batch_size=3)
    totals = f12.conditional_logprobs(pairs, tokenizer, model, batch_size=3)
    for (_, a), values, (total, n) in zip(pairs, tokens, totals):
        assert len(values) == len(a) == n
        assert sum(values) == pytest.approx(total, abs=1e-3)


def test_score_uses_both_prompts_for_every_answer(tmp_path):
    rows = [{"sample_id": f"{c}{g}", "prompt_id": "p", "condition": c, "prompt_text": t, "response": "abc" + g}
            for c, t in (("en_suffix", "english"), ("he_prompt", "hebrew!!")) for g in "xy"]
    path = tmp_path / "t.jsonl"
    f17.score(rows, path, tiny)
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert [s["sample_id"] for s in saved] == [r["sample_id"] for r in rows]
    # Same answer, so the same scores whatever its label: the file does not leak which prompt was sent.
    assert saved[0]["given_en"] == pytest.approx(saved[2]["given_en"], abs=1e-3)
    assert saved[0]["given_he"] == pytest.approx(saved[2]["given_he"], abs=1e-3)
    diffs = f17.load_diffs(rows, path)
    assert [len(x) for x in diffs] == [4] * 4
    with pytest.raises(ValueError):
        f17.load_diffs(rows[:3], path)


def test_token_features():
    sd, top3, bottom3, first5, positive = f17.token_features(np.array([1., 1, 1, 1, 1, -4, 0, 9]))
    assert (top3, first5, positive) == (pytest.approx(11 / 3), 1, 0.75)
    assert bottom3 == pytest.approx(-1) and sd > 0
    assert np.isfinite(f17.token_features(np.array([0.5]))).all()  # a one-token answer


def test_totals_must_match_f16():
    rows = [{"sample_id": str(i)} for i in range(4)]
    en, he = [-10., -50, -90, -200], [-12., -47, -91, -196]
    tokens = [{"sample_id": str(i), "given_en": [a, 0.], "given_he": [b, 0.]} for i, (a, b) in enumerate(zip(en, he))]
    saved = lambda x, y: [{"sample_id": str(i), "logp_given_en": a + 0.1 * (i % 2), "logp_given_he": b}
                          for i, (a, b) in enumerate(zip(x, y))]
    assert f17.check_totals(rows, tokens, saved(en, he))["ratio"] > 0.95
    with pytest.raises(ValueError):
        f17.check_totals(rows, tokens, saved(he, en))  # the two prompts swapped
    with pytest.raises(ValueError):
        f17.check_totals(rows, tokens, saved(en[::-1], he[::-1]))  # answers misaligned


@pytest.mark.parametrize("a, b, expected", [
    ((0.02, 0.01), (0.01, 0.30), "f17"),       # one clear gain is enough
    ((0.02, 0.20), (0.01, 0.30), "f12_all"),   # higher, but may be noise
    ((0.05, 0.01), (-0.02, 0.01), "f12_all"),  # a significant loss for one generator
    ((-0.02, 0.01), (0.01, 0.30), "f12_all"),
])
def test_rule_for_replacing_f12_all(a, b, expected):
    report = {g: {"f12_all": {"auc": 0.66}, "f17": {"auc": 0.66 + diff, "vs_f12_all": {"diff": diff, "p_holm": p}}}
              for g, (diff, p) in zip("ab", (a, b))}
    assert f17.choose(report) == expected


def test_f14_loader_keeps_ok_answers_and_knows_both_prompts():
    rows = f17.load_split("f14")
    assert len(rows) == 2397 == len({r["sample_id"] for r in rows})
    assert len({(r["prompt_id"], r["condition"]) for r in rows}) == 1200
