from src.evaluation.interim_figures import rows


def test_rows_use_test_split_numbers():
    by_label = dict(rows())
    # Values from results/metrics/d3_baselines.md, d4_dictabert.md and e8_checks.md (test, not train CV).
    assert by_label["Artifacts (12 surface features) + LR"]["nemotron"]["auc"] == 0.609
    assert by_label["DictaBERT, fine-tuned"]["gpt-5-mini"]["auc"] == 0.548
    assert by_label["Length only + LR"]["nemotron"]["auc"] == 0.598
    assert by_label["Artifacts + boosted trees"]["gpt-5-mini"]["auc"] == 0.514
    assert len(by_label) == 6
