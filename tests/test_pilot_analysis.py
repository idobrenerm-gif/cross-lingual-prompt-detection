"""Tests for the pilot analysis (no API calls)."""
import numpy as np

from src.evaluation import pilot_analysis as pa


def _rows(n=40, signal=True):
    rows = []
    for i in range(n):
        for cond in pa.CONDITIONS:
            text = "תשובה קצרה." if (signal and cond == pa.POSITIVE) else "תשובה ארוכה יותר עם עוד כמה מילים."
            rows.append({"prompt_id": f"p{i}", "condition": cond, "task_type": "open_qa",
                         "status": "ok", "response": text,
                         "checks": {"chars": len(text)}, "attempts": [{}]})
    return rows


def test_grouped_cv_finds_a_planted_length_signal():
    rows = _rows()
    res = pa.auc_with_ci(rows, pa.grouped_cv_scores(rows, "artifacts_lr"))
    assert res["auc"] > 0.95 and res["paired_accuracy"] > 0.95


def test_no_signal_gives_chance_level():
    rows = _rows(signal=False)
    res = pa.auc_with_ci(rows, pa.grouped_cv_scores(rows, "artifacts_lr"))
    assert abs(res["auc"] - 0.5) < 0.1


def test_ok_rows_keeps_only_complete_pairs():
    rows = _rows(4)
    rows[0]["status"] = "error"
    kept = pa.ok_rows(rows)
    assert {r["prompt_id"] for r in kept} == {"p1", "p2", "p3"}
    assert len(kept) == 6


def test_paired_accuracy_pairs_within_each_generator_when_pooled():
    # Generator g ranks its pair right; generator h ranks it wrong. Pooled: 1 of 2 pairs right.
    # Before the fix, pairs were keyed by prompt only and h's scores overwrote g's.
    rows, scores = [], []
    for gen, (s_en, s_he) in (("g", (0.9, 0.1)), ("h", (0.2, 0.3))):
        for cond, s in ((pa.POSITIVE, s_en), (pa.NEGATIVE, s_he)):
            rows.append({"prompt_id": "p0", "generator": gen, "condition": cond})
            scores.append(s)
    assert pa.auc_with_ci(rows, np.array(scores))["paired_accuracy"] == 0.5
