"""Tests for the d4 BERT run helpers (no model is trained)."""
import json

import numpy as np

from src.evaluation import baselines as bl
from src.training import bert_c3


def _rows(n=30):
    return [{"sample_id": f"p{i}__{c}", "prompt_id": f"p{i}", "condition": c, "generator": "g",
             "task_type": "open_qa"} for i in range(n) for c in ("he_prompt", "en_suffix")]


def test_baseline_scores_align_by_sample_id_and_compare(tmp_path):
    rows = _rows()
    y = bl.labels(rows)
    noise = np.random.default_rng(0).random(len(rows))
    # Write the baseline file in reverse order: alignment must use sample_id, not position.
    path = tmp_path / "d3_baselines_artifacts_lr_g_test.jsonl"
    path.write_text("\n".join(json.dumps({"sample_id": r["sample_id"], "score_en_suffix": s})
                              for r, s in reversed(list(zip(rows, noise)))))
    assert np.allclose(bert_c3.baseline_scores(rows, "g", "artifacts_lr", tmp_path), noise)
    assert bert_c3.baseline_scores(rows, "g", "tfidf_char_lr", tmp_path) is None

    res = bert_c3.evaluate(rows, y + 0.0, "g", tmp_path)
    assert res["auc"] == 1.0 and set(res["vs_baselines"]) == {"artifacts_lr"}
    assert res["vs_baselines"]["artifacts_lr"]["ci95"][0] > 0
    report = {"model": "m", "positive_label": "en_suffix", "negative_label": "he_prompt",
              "settings": {}, "device": "cpu", "truncated_share": 0.0,
              "results": {"joint": dict(res, by_generator={"g": res})}}
    assert "| joint | g | artifacts_lr |" in bert_c3.to_markdown(report)
