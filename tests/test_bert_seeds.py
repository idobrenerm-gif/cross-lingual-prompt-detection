"""Test the f1 run loop with a stand-in for training (no model is loaded)."""
import json
import sys

import numpy as np

from src.training import bert_seeds as bs


def test_parts_never_overlap_and_finished_runs_are_skipped(tmp_path, monkeypatch):
    calls = []

    def fake(train_texts, train_y, test_texts, args, device):
        calls.append((len(train_texts), len(test_texts)))
        assert len(train_texts) == len(train_y)
        return np.random.random(len(test_texts))

    monkeypatch.setattr(bs, "PRED", tmp_path)
    monkeypatch.setattr(bs.bert_cv, "fine_tune_and_score", fake)
    monkeypatch.setattr(bs.bert_cv, "pick_device", lambda: None)
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "f1")])
    bs.main()
    assert len(calls) == 12 and calls[0] == (1904, 480) and calls[-1] == (2384, 596)
    first = (tmp_path / "f1.json").read_text()
    aucs = [r["auc"] for r in json.loads(first)["results"]["test"]["nemotron"]["runs"]]
    assert len(set(aucs)) > 1  # seeds differ
    bs.main()
    assert len(calls) == 12 and (tmp_path / "f1.json").read_text() == first

    rows = bs.load(bs.C3 / "train.jsonl")
    fit, held = bs.split("fold0", rows, [])
    assert not {r["prompt_id"] for r in fit} & {r["prompt_id"] for r in held}
