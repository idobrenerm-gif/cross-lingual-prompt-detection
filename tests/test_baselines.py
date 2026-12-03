"""Tests for the d3 baselines (no API calls)."""
from src.evaluation import baselines as bl
from src.evaluation import pilot_analysis as pa


def _rows(n=40):
    rows = []
    for i in range(n):
        for cond in pa.CONDITIONS:
            text = "תשובה קצרה." if cond == pa.POSITIVE else "תשובה ארוכה יותר עם עוד כמה מילים."
            rows.append({"prompt_id": f"p{i}", "condition": cond, "task_type": "open_qa",
                         "generator": "g", "response": text, "fold": i % 5})
    return rows


def test_cv_on_fixed_folds_finds_a_planted_signal():
    rows = _rows()
    res = pa.auc_with_ci(rows, bl.cv_scores(rows, "artifacts_lr"))
    assert res["auc"] > 0.95


def test_split_by_generator_adds_joint():
    rows = _rows(2)
    rows[0]["generator"] = "h"
    out = bl.split_by_generator(rows)
    assert set(out) == {"g", "h", "joint"} and len(out["joint"]) == 4


def test_paired_auc_diff_sees_a_better_model_and_no_gap_for_itself():
    import numpy as np
    rows = _rows()
    y = bl.labels(rows)
    good, noise = y + 0.0, np.random.default_rng(0).random(len(rows))
    better = bl.paired_auc_diff(rows, good, noise)
    assert better["diff"] > 0.3 and better["ci95"][0] > 0 and better["p"] < 0.01
    same = bl.paired_auc_diff(rows, noise, noise)
    assert same["diff"] == 0 and same["p"] == 1.0
