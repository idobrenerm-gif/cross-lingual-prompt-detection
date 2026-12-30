"""Tests for f16 with made-up numbers (nothing is downloaded)."""
from src.evaluation import llr_models as f16


def test_only_the_language_model_changes_between_candidates():
    assert f16.CANDIDATES[0] == "f12" and len(f16.CANDIDATES) == len(f16.MODELS) + 2
    for m in f16.MODELS:
        assert f16.SETS[f"f12_{m}"] == ("surface", "echo", m)


def test_choice_is_the_best_mean_over_generators_and_ignores_descriptive_sets():
    report = {g: {s: {"auc": 0.6} for s in f16.SETS} for g in ("a", "b")}
    assert f16.choose(report) == "f12"  # a tie keeps the current detector
    report["a"]["llr_qwen7b"]["auc"] = 0.99
    report["a"]["f12_all"]["auc"], report["b"]["f12_all"]["auc"] = 0.70, 0.45
    report["b"]["f12_dictalm2"]["auc"] = 0.62
    assert f16.choose(report) == "f12_dictalm2"
