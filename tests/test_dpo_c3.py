"""Tests for the f2 data and scoring helpers (tiny random model, nothing is downloaded)."""
import numpy as np
import pytest

from src.training import dpo_c3 as dpo


def _rows(n=6):
    return [{"prompt_id": f"p{i}", "generator": g, "condition": c, "response": f"{g}{i}{c}"}
            for i in range(n) for g in ("a", "b") for c in ("he_prompt", "en_suffix")]


def test_pairs_match_prompt_and_generator_and_e_is_chosen():
    pairs = dpo.make_pairs(_rows())
    assert len(pairs) == 12
    for p in pairs:
        assert p["chosen"].endswith("en_suffix") and p["rejected"].endswith("he_prompt")
        assert p["chosen"][:2] == p["rejected"][:2]
    limited = dpo.limit_prompts(_rows(), 2, seed=0)
    assert len(limited) == 8 and len(dpo.make_pairs(limited)) == 4


def test_score_is_trained_minus_original_log_probability():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    base = Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
    model = peft.get_peft_model(base, peft.LoraConfig(r=2, target_modules="all-linear", task_type="CAUSAL_LM"))
    tok = lambda t: {"input_ids": [ord(c) for c in t]}
    rows = [{"response": "abc"}, {"response": "a longer one"}]
    assert np.allclose(dpo.dpo_scores(rows, model, tok), 0, atol=1e-4)  # untrained adapter changes nothing
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.5)
    got = dpo.dpo_scores(rows, model, tok)

    def logp(text):
        x = torch.tensor([tok(dpo.PREFIX + text + dpo.PREFIX)["input_ids"]])
        with torch.no_grad():
            return -model(input_ids=x, labels=x).loss.item() * (x.shape[1] - 1)
    for row, value in zip(rows, got):
        with model.disable_adapter():
            original = logp(row["response"])
        assert value == pytest.approx(logp(row["response"]) - original, abs=1e-2)
        assert abs(value) > 1e-2
