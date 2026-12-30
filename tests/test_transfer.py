"""Test for the f4/f5 table: each cell must come from the right training generator."""
import json

import pytest

from src.evaluation import detectability as d
from src.evaluation import transfer as t


def test_cells_come_from_the_right_model(monkeypatch, tmp_path):
    monkeypatch.setattr(d, "N_BOOT", 200)
    monkeypatch.setattr(d, "DPO", tmp_path)
    monkeypatch.setattr(t, "RERUN", tmp_path / "{g}_final_both_scores.jsonl")
    monkeypatch.setitem(d.METHODS, "dpo", ("", tmp_path / "{g}_final_scores.jsonl", None))
    monkeypatch.setattr(t, "METHODS", {"dpo": "DPO", "perplexity": "Perplexity"})
    rows = [{"sample_id": f"{i}{c}{g}", "prompt_id": f"p{i}", "generator": g, "condition": c, "response": "x" * (i + 1)}
            for i in range(20) for g in d.GENS for c in ("he_prompt", "en_suffix")]
    is_e = lambda r: r["condition"] == "en_suffix"

    def write(name, score, gens):
        (tmp_path / name).write_text("".join(json.dumps({"sample_id": r["sample_id"], "score_en_suffix": score(r)})
                                             + "\n" for r in rows if r["generator"] in gens))
    for g in d.GENS:  # right on its own generator, reversed on the other one
        write(f"{g}_final_scores.jsonl", lambda r: float(is_e(r)), [g])
        write(f"{g}_final_both_scores.jsonl", lambda r: float(is_e(r) == (r["generator"] == g)), d.GENS)
    # opposite perplexity directions in the two generators
    log_ppl = {r["sample_id"]: float(is_e(r) == (r["generator"] == "nemotron")) for r in rows}

    report = t.analyse(rows, rows, log_ppl)
    assert report["missing"] == [f"trained on joint, tested on {g}" for g in d.GENS]
    for g in d.GENS:
        for m in ("dpo", "perplexity"):
            r = report["results"][m][g]
            assert r["own"]["auc"] == 1 and r["other"]["auc"] == 0
            assert r["other"]["vs_own"]["diff"] == -1
        assert report["dpo_rerun"][g]["spearman"] == pytest.approx(1)
    assert "not run" in t.to_markdown(report)
