"""f4 and f5: which generator should a detector be trained on, and does it transfer to the other one?

For every test generator, three detectors with the same method: trained on that generator ("own"),
on both ("joint"), and on the other one ("other"). f4 = joint minus own. f5 = the transfer matrix:
does "other" differ from chance (an AUC below 0.5 means the cue is reversed),
and how much is lost against "own"?

Rules, fixed on 2026-12-30 before the DPO models of f4 and f5 were trained:
  - Same settings as f2, one seed, one run on test. Nothing is chosen from these results.
  - The "own" DPO scores are the reported f2 final run. The f2 models were not kept, so the two
    models are trained again for the transfer; the agreement of the two runs is reported.
  - A joint model sees twice as many pairs (and steps) as an own model, so f4 compares the two
    options as they would be used, not the effect of mixing generators alone.
  - Perplexity trains nothing: only its direction (is E higher or lower?) comes from the training
    generator, so its transfer asks whether the direction is the same in both.
  - 95% bootstrap intervals over prompts, Holm correction over all methods and generators, per question.
DictaBERT has no "other" column: its transfer was not run. Its own and joint scores are the d4 run.

    python -m src.evaluation.transfer --out results/metrics/f4_f5_transfer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.stats import spearmanr

from src.evaluation import detectability as d
from src.evaluation import e8_checks as e8
from src.evaluation import perplexity as ppl
from src.evaluation import pilot_analysis as pa
from src.evaluation.baselines import labels, load, split_by_generator

OTHER = {"gpt-5-mini": "nemotron", "nemotron": "gpt-5-mini"}
METHODS = {"dpo": "Qwen, DPO-like training", "dictabert": "DictaBERT, fine-tuned (d4)",
           "artifacts_lr": "12 surface features + LR", "length_lr": "Length only + LR",
           "tfidf_char_lr": "TF-IDF characters + LR", "perplexity": "Perplexity, untrained Qwen"}
RERUN = d.DPO / "{g}_final_both_scores.jsonl"


def scores_of(method: str, trained_on: str, gen: str, train: dict, test: dict, log_ppl: dict) -> dict | None:
    """sample id -> score on the test answers of `gen`; None if the run is not available."""
    fit, held = train[trained_on], test[gen]
    if method == "perplexity":
        return d.perplexity_scores(fit, held, log_ppl)
    if method == "dictabert":
        return None if trained_on == OTHER[gen] else d.read_scores("d4_dictabert_{g}_test.jsonl", trained_on)
    if method == "dpo":
        return d.read_scores(d.METHODS["dpo"][1] if trained_on == gen else RERUN, trained_on)
    predict = e8.fit_predict if method == "length_lr" else pa.fit_predict
    s = predict(method, [r["response"] for r in fit], labels(fit), [r["response"] for r in held])
    return {r["sample_id"]: float(v) for r, v in zip(held, s)}


def compare(cells: dict[str, dict]) -> dict:
    """cells: "own" / "joint" / "other" -> by_prompt pairs, for one method and one test generator."""
    out: dict = {}
    for name, pairs in cells.items():
        auc, boot = d.bootstrap(pairs, sorted(pairs))
        out[name] = {"auc": auc, "ci95": d.interval(boot), "vs_chance": {"p": d.p_value(boot - 0.5)}}
        if name != "own":
            out[name]["vs_own"] = d.difference(pairs, cells["own"])
    return out


def analyse(train_rows: list[dict], test_rows: list[dict], log_ppl: dict) -> dict:
    train, test = split_by_generator(train_rows), split_by_generator(test_rows)
    report: dict = {"results": {}, "missing": [], "dpo_rerun": {}, "perplexity_direction": {}}
    for m in METHODS:
        for g in d.GENS:
            cells = {}
            for name, source in (("own", g), ("joint", "joint"), ("other", OTHER[g])):
                s = scores_of(m, source, g, train, test, log_ppl)
                if s is not None:
                    cells[name] = d.by_prompt(test[g], s)
                    assert len(cells[name]) == len(test[g]) // 2, f"{m}, {source}: scores do not cover the test set"
                elif m == "dpo":
                    report["missing"].append(f"trained on {source}, tested on {g}")
            report["results"].setdefault(m, {})[g] = compare(cells)
    every = [r for by_gen in report["results"].values() for r in by_gen.values()]
    for name in ("joint", "other"):
        d.add_holm([r[name]["vs_own"] for r in every if name in r])
    d.add_holm([r["other"]["vs_chance"] for r in every if "other" in r])

    for g in d.GENS:
        first, again = d.read_scores(d.METHODS["dpo"][1], g), d.read_scores(RERUN, g)
        if first and again:
            pairs = d.by_prompt(test[g], again)
            report["dpo_rerun"][g] = {
                "auc": d.bootstrap(pairs, sorted(pairs))[0],
                "spearman": float(spearmanr([first[i] for i in first], [again[i] for i in first]).statistic)}
        report["perplexity_direction"][g] = {
            split: ppl.paired_difference(rows[g], [log_ppl[r["sample_id"]] for r in rows[g]])
            for split, rows in (("train", train), ("test", test))}
    return report


def to_markdown(report: dict) -> str:
    ci = lambda x, sign="": f"[{x[0]:{sign}.3f}, {x[1]:{sign}.3f}]"
    p = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"
    auc = lambda r: f"{r['auc']:.3f} {ci(r['ci95'])}"
    diff = lambda r: f"{r['diff']:+.3f} {ci(r['ci95'], '+')}"
    rows = [(METHODS[m], g, r) for m, by_gen in report["results"].items() for g, r in by_gen.items()]
    md = ["# Joint vs per-generator training (f4) and transfer between generators (f5)", "",
          "Rules and definitions: docstring of `src/evaluation/transfer.py`, fixed before the DPO models were "
          "trained. Test AUC with 95% bootstrap intervals over prompts; `Holm` = p corrected for all methods and "
          "both generators, per question.", ""]
    if report["missing"]:
        md += ["**DPO runs not available yet:** " + "; ".join(report["missing"]) + ".", ""]
    md += ["## f4: one joint model or one model per generator?", "",
           "| method | test generator | trained on the same generator | trained on both | joint minus own [95% CI] "
           "| p | Holm p |", "|" + "---|" * 7]
    md += [f"| {m} | {g} | {auc(r['own'])} | {auc(r['joint'])} | {diff(r['joint']['vs_own'])} | "
           f"{p(r['joint']['vs_own']['p'])} | {p(r['joint']['vs_own']['p_holm'])} |" for m, g, r in rows if "joint" in r]
    md += ["", "## f5: transfer matrix", "", "| method | trained on | tested on gpt-5-mini | tested on nemotron |",
           "|---|---|---|---|"]
    for m, by_gen in report["results"].items():
        for source in (*d.GENS, "both"):
            cells = [by_gen[g].get("joint" if source == "both" else "own" if source == g else "other") for g in d.GENS]
            md.append(f"| {METHODS[m]} | {source} | " + " | ".join(auc(c) if c else "not run" for c in cells) + " |")
    md += ["", "| method | trained on | tested on | differs from 0.5, Holm p | transfer minus own [95% CI] | p | Holm p |",
           "|" + "---|" * 7]
    md += [f"| {m} | {OTHER[g]} | {g} | {p(r['other']['vs_chance']['p_holm'])} | {diff(r['other']['vs_own'])} | "
           f"{p(r['other']['vs_own']['p'])} | {p(r['other']['vs_own']['p_holm'])} |" for m, g, r in rows if "other" in r]
    md += ["", "## Direction of the perplexity difference", "",
           "Log perplexity of the E answer minus the H answer to the same prompt.", "",
           "| generator | split | E - H [95% CI] | Wilcoxon p |", "|---|---|---|---|"]
    md += [f"| {g} | {s} | {x['mean']:+.3f} {ci(x['ci95'], '+')} | {p(x['p'])} |"
           for g, by_split in report["perplexity_direction"].items() for s, x in by_split.items()]
    if report["dpo_rerun"]:
        md += ["", "## Do the retrained DPO models match f2?", "",
               "| generator | f2 test AUC | retrained test AUC | Spearman of the two scores |", "|---|---|---|---|"]
        md += [f"| {g} | {report['results']['dpo'][g]['own']['auc']:.3f} | {x['auc']:.3f} | {x['spearman']:.3f} |"
               for g, x in report["dpo_rerun"].items()]
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    args = ap.parse_args()
    log_ppl = {r["sample_id"]: r["log_ppl"] for r in load(d.PRED / "f11_perplexity_scores.jsonl")}
    report = analyse(load(e8.C3 / "train.jsonl"), load(e8.C3 / "test.jsonl"), log_ppl)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
