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
