"""Test for the length-matched AUC of the f2 analysis."""
import numpy as np
import pytest

from src.evaluation import detectability as d
from src.evaluation import dpo_analysis as da


def test_matched_auc_removes_a_score_that_is_only_length(monkeypatch):
    monkeypatch.setattr(d, "N_BOOT", 200)
    rng = np.random.default_rng(0)
    lengths = {f"p{i}": (float(rng.integers(10, 60)), float(rng.integers(40, 90))) for i in range(100)}
    scores = {p: (-e, -h) for p, (e, h) in lengths.items()}
    plain = d.bootstrap(scores, sorted(scores))[0]
    assert plain > 0.8
    assert da.matched_auc(scores, lengths, 1e9)[0] == pytest.approx(plain)
    assert da.matched_auc(scores, lengths, 0)[0] == 0.5
