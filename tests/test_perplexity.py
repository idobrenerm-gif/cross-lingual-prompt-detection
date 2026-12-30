"""Tests for f11 with a tiny random model (nothing is downloaded)."""
import numpy as np
import pytest

from src.evaluation import perplexity as px


def test_batched_losses_equal_the_lecturers_one_by_one_loss():
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=2, num_attention_heads=2,
                                         num_key_value_heads=2)).eval()
    tokenizer = lambda t: {"input_ids": [ord(c) for c in t]}
    texts = ["a longer answer than the others", "ab", "short one"]
    got = px.answer_losses(texts, tokenizer, model, batch_size=3)
    for text, (loss, n) in zip(texts, got):
        x = torch.tensor([tokenizer(text)["input_ids"]])
        assert loss == pytest.approx(model(x, labels=x).loss.item(), abs=1e-4)
        assert n == len(text) - 1
    with pytest.raises(ValueError):
        px.answer_losses(["a"], tokenizer, model)


def test_direction_comes_from_train_not_test():
    rows = [{"prompt_id": f"p{i}", "condition": c, "generator": "g", "task_type": "qa",
             "response": "x" * (i + 5)} for i in range(20) for c in ("he_prompt", "en_suffix")]
    e_low = np.array([i // 2 * 0.01 - i % 2 for i in range(40)])
    report, scores = px.analyse(rows, rows, e_low, -e_low)
    assert report["direction"] == "E lower"
    assert report["train"]["auc"]["auc"] == 1.0 and report["test"]["auc"]["auc"] == 0.0
    assert report["train"]["paired"]["mean"] == pytest.approx(-1)
    assert np.allclose(scores, e_low)
