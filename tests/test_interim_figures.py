from src.evaluation.interim_figures import rows


def test_rows_use_test_split_numbers():
    by_label = dict(rows())
    # Values from results/metrics/d3_baselines.md and d4_dictabert.md (test, not train CV).
    assert by_label["Artifacts (length, script ratios) + LR"]["nemotron"]["auc"] == 0.609
    assert by_label["DictaBERT, fine-tuned"]["gpt-5-mini"]["auc"] == 0.548
    assert len(by_label) == 4
