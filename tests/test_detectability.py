"""Tests for the f7 statistics on small made-up scores."""
import numpy as np
import pytest
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from src.evaluation import detectability as dt


def _pairs(shift, n=80, seed=0):
    rng = np.random.default_rng(seed)
    return {f"p{i}": (rng.normal(shift), rng.normal()) for i in range(n)}


def test_auc_and_paired_difference():
    a, b = _pairs(1.0), _pairs(0.0, seed=1)
    prompts = sorted(a)
    auc, boot = dt.bootstrap(a, prompts)
    e, h = np.array([a[p] for p in prompts]).T
    assert auc == pytest.approx(roc_auc_score([1] * 80 + [0] * 80, np.r_[e, h]))
    assert abs(boot.mean() - auc) < 0.01
    d = dt.difference(a, b)
    assert d["diff"] > 0 and d["ci95"][0] > 0 and d["p"] < 0.01
    same = dt.difference(a, a)
    assert same["diff"] == 0 and same["p"] == 1.0
    assert dt.difference(a, {k: b[k] for k in prompts[:30]})["n_prompts"] == 30


def test_mcnemar_counts_ties_as_wrong():
    a = {"1": (2, 1), "2": (2, 1), "3": (1, 1), "4": (2, 1)}
    b = {"1": (1, 2), "2": (1, 1), "3": (2, 1), "4": (2, 1)}
    got = dt.mcnemar(a, b)
    assert (got["only_method"], got["only_baseline"]) == (2, 1)
    assert got["p"] == pytest.approx(binomtest(2, 3).pvalue)


def test_holm():
    tests = [{"p": 0.01}, {"p": 0.04}, {"p": 0.03}]
    dt.add_holm(tests)
    assert [t["p_holm"] for t in tests] == pytest.approx([0.03, 0.06, 0.06])


def test_score_method_is_chosen_on_fold0_not_on_test(monkeypatch):
    rows = lambda split: [{"sample_id": f"{split}{g}{i}{c}", "generator": g, "prompt_id": f"{split}{i}", "condition": c,
                           "response": "x" * (5 + i % 7), "fold": i % 2, "split": split}
                          for g in dt.GENS for i in range(40) for c in ("he_prompt", "en_suffix")]
    train, test = rows("train"), rows("test")
    e = lambda r: float(r["condition"] == "en_suffix")
    good = lambda rs: {r["sample_id"]: e(r) for r in rs}
    bad = lambda rs: {r["sample_id"]: 0.0 for r in rs}
    monkeypatch.setattr(dt, "METHODS", {m: (m, m, None) for m in ("artifacts_lr", "dictabert", "dpo")})
    monkeypatch.setattr(dt, "N_BOOT", 200)
    # dpo is perfect on test but useless on fold 0; dictabert is the other way round
    monkeypatch.setattr(dt, "read_scores", lambda name, g: (good if name == "dpo" else bad)(test))
    monkeypatch.setattr(dt, "fold0_scores", lambda m, tr, g, l: (good if m == "dictabert" else bad)(tr))
    report = dt.analyse(train, test, {})
    assert report["score"]["method"] == "dictabert" and not report["score"]["provisional"]
    assert report["score"]["scores"]["nemotron"]["auc"] == 0.5
    assert report["methods"]["dpo"]["nemotron"]["auc"] == 1.0
