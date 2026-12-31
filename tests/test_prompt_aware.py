"""Tests for f12 and f13 with made-up data and a tiny random model (nothing is downloaded)."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation import prompt_aware as f12


def test_conditional_logprob_scores_only_the_answer():
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2)).eval()
    tokenizer = lambda t: {"input_ids": [ord(c) for c in t]}
    pairs = [("prompt one", "answer"), ("a much longer second prompt", "ab"), ("prompt one", "xyz")]
    for (p, a), (logp, n) in zip(pairs, f12.conditional_logprobs(pairs, tokenizer, model, batch_size=3)):
        x = torch.tensor([tokenizer(p + "\n" + a)["input_ids"]])
        lp = model(x).logits[0, :-1].log_softmax(-1).gather(1, x[0, 1:, None])[:, 0]
        assert logp == pytest.approx(lp[-len(a):].sum().item(), abs=1e-3)
        assert n == len(a)


def test_echo_counts_repeated_prompt_words():
    prompt = "ציין סרט קומדיה אילם"
    assert f12.echo_features("סרט קומדיה אילם", prompt)[0] == 0.75
    assert f12.echo_features("אורות העיר", prompt) == [0, 0, 0]
    assert f12.echo_features("הקומדיה", prompt)[1] > 0  # a prefixed word still matches by 4-grams


def test_out_of_fold_scores_find_a_real_signal_and_nothing_in_swapped_labels():
    rng = np.random.default_rng(0)
    rows = [{"prompt_id": f"p{i}", "fold": i % 5} for i in range(300) for _ in range(2)]
    y, folds = np.tile([0, 1], 300), np.array([r["fold"] for r in rows])
    x = np.c_[y + rng.normal(size=600), rng.normal(size=(600, 5))]
    for tune in (False, True):
        assert roc_auc_score(y, f12.oof_scores(x, y, folds, tune)) > 0.7
        fake = f12.swap_within_prompts(rows, y, rng)
        assert (fake.reshape(-1, 2).sum(1) == 1).all()
        assert abs(roc_auc_score(fake, f12.oof_scores(x, fake, folds, tune)) - 0.5) < 0.08
