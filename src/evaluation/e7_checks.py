"""e7: checks asked for by the course reviewer bot (docs/E7_BOT_REVIEW.md), on files we have.

1. Length control: paired accuracy of DictaBERT (d4) and artifacts-only LR (d3) on test pairs,
   split by how the two answers' lengths relate. If a judge only reads "H is longer", it is
   right on pairs where H is longer and wrong where E is longer; a signal beyond length shows
   as paired accuracy above 0.5 on pairs of near-equal length and on pairs where E is longer.
2. Data quality per generator x condition, on all kept answers (train and test).
3. Paired error rate of the joint DictaBERT per generator x task type, on the whole test set.
4. Translation sensitivity: test AUC without prompts whose Hebrew translation kept Latin words.

Test pairs are read for reporting only, not for tuning (D-041).

    python -m src.evaluation.e7_checks --out results/metrics/e7_checks
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.evaluation import pilot_analysis as pa

C3 = Path("data/processed/c3")
PRED = Path("results/predictions")
TRANSLATIONS = Path("data/processed/c1_translations.jsonl")
GENS = ("gpt-5-mini", "nemotron")
E, H = "en_suffix", "he_prompt"
NEAR_EQUAL = 10  # characters: |len(E) - len(H)| at most this counts as "same length"
# Refusal openers seen in the d5 error reading; a heuristic, not a classifier.
REFUSAL = re.compile(r"(לא אוכל|אינני יכול|איני יכול|אני לא יכול|לא אוכל לעזור|I can't|I cannot)")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def pairs_with_scores(rows: list[dict], preds: list[dict]) -> list[dict]:
    """One dict per (generator, prompt): lengths and scores of the E and H answers."""
    score = {p["sample_id"]: p["score_en_suffix"] for p in preds}
    out: dict[tuple, dict] = {}
    for r in rows:
        if r["sample_id"] not in score:
            continue
        d = out.setdefault((r["generator"], r["prompt_id"]),
                           {"generator": r["generator"], "prompt_id": r["prompt_id"],
                            "task_type": r["task_type"]})
        d[f"len_{r['condition']}"] = len(r["response"])
        d[f"s_{r['condition']}"] = score[r["sample_id"]]
    return [d for d in out.values() if f"s_{E}" in d and f"s_{H}" in d]


def length_group(p: dict) -> str:
    diff = p[f"len_{E}"] - p[f"len_{H}"]
    if abs(diff) <= NEAR_EQUAL:
        return "near_equal"
    return "E_longer" if diff > 0 else "H_longer"


def paired_acc_ci(pairs: list[dict], seed: int = pa.SEED, n_boot: int = pa.N_BOOT) -> dict:
    """Share of pairs where the E answer scores higher (ties count half), bootstrap CI over pairs.
    Each pair is one prompt of one generator, so pairs are independent units."""
    if not pairs:
        return {"n": 0, "acc": None, "ci95": None}
    hit = np.array([1.0 if p[f"s_{E}"] > p[f"s_{H}"] else 0.5 if p[f"s_{E}"] == p[f"s_{H}"] else 0.0
                    for p in pairs])
    rng = np.random.default_rng(seed)
    boot = hit[rng.integers(0, len(hit), (n_boot, len(hit)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(hit), "acc": round(float(hit.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def length_control(test: list[dict]) -> list[dict]:
    rows = []
    for model, files in {
        "dictabert (per generator)": {g: f"d4_dictabert_{g}_test.jsonl" for g in GENS},
        "dictabert (joint)": {g: "d4_dictabert_joint_test.jsonl" for g in GENS},
        "artifacts_lr (per generator)": {g: f"d3_baselines_artifacts_lr_{g}_test.jsonl" for g in GENS},
    }.items():
        for gen in GENS:
            pairs = [p for p in pairs_with_scores(test, load(PRED / files[gen])) if p["generator"] == gen]
            for grp in ("all", "H_longer", "near_equal", "E_longer"):
                sel = pairs if grp == "all" else [p for p in pairs if length_group(p) == grp]
                rows.append({"model": model, "generator": gen, "length_group": grp, **paired_acc_ci(sel)})
    return rows


def data_quality(rows: list[dict]) -> list[dict]:
    out = []
    for gen in GENS:
        g = [r for r in rows if r["generator"] == gen]
        by_prompt: dict[str, dict] = {}
        for r in g:
            by_prompt.setdefault(r["prompt_id"], {})[r["condition"]] = r["response"].strip()
        identical = sum(1 for v in by_prompt.values() if v.get(E) == v.get(H))
        texts: dict[str, set] = {}
        for r in g:
            texts.setdefault(r["response"].strip(), set()).add(r["prompt_id"])
        for cond in (E, H):
            rs = [r for r in g if r["condition"] == cond]
            n = len(rs)
            dup = sum(1 for r in rs if len(texts[r["response"].strip()]) > 1)
            out.append({
                "generator": gen, "condition": cond, "answers": n,
                "empty": sum(not r["response"].strip() for r in rs),
                "refusal_heuristic": sum(bool(REFUSAL.search(r["response"])) for r in rs),
                "over_280": sum(r["checks"]["over_280"] for r in rs),
                "has_latin": sum(r["checks"]["latin_letters"] > 0 for r in rs),
                "has_line_breaks": sum(r["checks"]["line_breaks"] > 0 for r in rs),
                "emoji": sum(r["checks"]["emoji"] for r in rs),
                "exact_dup_across_prompts": dup,
                "identical_E_H_pairs": identical,
                "mean_chars": round(float(np.mean([len(r["response"]) for r in rs])), 1),
            })
    return out


def error_rates(test: list[dict]) -> list[dict]:
    pairs = pairs_with_scores(test, load(PRED / "d4_dictabert_joint_test.jsonl"))
    out = []
    for gen in GENS:
        for task in sorted({p["task_type"] for p in pairs}) + ["all"]:
            sel = [p for p in pairs if p["generator"] == gen and task in ("all", p["task_type"])]
            err = sum(p[f"s_{H}"] > p[f"s_{E}"] for p in sel)
            out.append({"generator": gen, "task_type": task, "pairs": len(sel), "errors": err,
                        "error_rate": round(err / len(sel), 3)})
    return out


def translation_sensitivity(test: list[dict]) -> list[dict]:
    latin = {t["prompt_id"] for t in load(TRANSLATIONS) if t["checks"]["latin_words"]}
    out = []
    for gen in GENS:
        for model, f in (("dictabert (per generator)", f"d4_dictabert_{gen}_test.jsonl"),
                         ("artifacts_lr (per generator)", f"d3_baselines_artifacts_lr_{gen}_test.jsonl")):
            score = {p["sample_id"]: p["score_en_suffix"] for p in load(PRED / f)}
            rows = [r for r in test if r["generator"] == gen]
            for subset, sel in (("all", rows), ("without_latin_prompts", [r for r in rows if r["prompt_id"] not in latin]),
                                ("only_latin_prompts", [r for r in rows if r["prompt_id"] in latin])):
                res = pa.auc_with_ci(sel, np.array([score[r["sample_id"]] for r in sel]))
                out.append({"generator": gen, "model": model, "subset": subset, **res})
    return out


MODEL_FILES = {  # per-generator models only, so every model is scored on the same answers
    "artifacts_lr": "d3_baselines_artifacts_lr_{g}_test.jsonl",
    "tfidf_char_lr": "d3_baselines_tfidf_char_lr_{g}_test.jsonl",
    "tfidf_word_lr": "d3_baselines_tfidf_word_lr_{g}_test.jsonl",
    "dictabert": "d4_dictabert_{g}_test.jsonl",
}


def compare_on(rows: list[dict], keep: set[str], label: dict) -> list[dict]:
    """AUC with CI of every model on the answers of the prompts in `keep`, and each
    model's paired-bootstrap AUC difference against artifacts_lr on the same answers."""
    from src.evaluation.baselines import paired_auc_diff
    sel = [r for r in rows if r["prompt_id"] in keep]
    scores = {}
    for m, f in MODEL_FILES.items():
        s = {p["sample_id"]: p["score_en_suffix"] for p in load(PRED / f.format(g=label["generator"]))}
        scores[m] = np.array([s[r["sample_id"]] for r in sel])
    out = []
    for m, s in scores.items():
        res = pa.auc_with_ci(sel, s)
        diff = None if m == "artifacts_lr" else paired_auc_diff(sel, s, scores["artifacts_lr"])
        out.append({**label, "model": m, "n_pairs": res["n_prompts"], "auc": res["auc"], "ci95": res["ci95"],
                    "minus_artifacts": None if diff is None else diff["diff"],
                    "diff_ci95": None if diff is None else diff["ci95"], "p": None if diff is None else diff["p"]})
    return out


def length_matched_auc(test: list[dict], tolerances=(5, 10, 20)) -> list[dict]:
    """All four models on exactly the same length-matched test pairs: |len(E) - len(H)| <= tol."""
    out = []
    for gen in GENS:
        rows = [r for r in test if r["generator"] == gen]
        lens: dict[str, dict] = {}
        for r in rows:
            lens.setdefault(r["prompt_id"], {})[r["condition"]] = len(r["response"])
        for tol in tolerances:
            keep = {p for p, v in lens.items() if abs(v[E] - v[H]) <= tol}
            out += compare_on(rows, keep, {"generator": gen, "tolerance": tol})
    return out


def near_dup_sensitivity(test: list[dict], threshold: float = 0.95) -> dict:
    """Drop test prompts that have a near-duplicate train prompt (d2 rule: some answer pair
    of the same generator with embedding cosine >= threshold), then rescore all models."""
    from src.evaluation import diversity, eda
    df = eda.load_c3()
    pairs = diversity.cross_split_prompt_pairs(df, diversity.load_or_embed(df), threshold)
    flagged = set(pairs["test_prompt"])
    rows_out = []
    for gen in GENS:
        rows = [r for r in test if r["generator"] == gen]
        all_p = {r["prompt_id"] for r in rows}
        rows_out += compare_on(rows, all_p, {"generator": gen, "subset": "all test"})
        rows_out += compare_on(rows, all_p - flagged, {"generator": gen, "subset": "without near-dup prompts"})
    return {"threshold": threshold, "prompt_pairs": len(pairs), "test_prompts_dropped": len(flagged),
            "results": rows_out}


def table(rows: list[dict]) -> list[str]:
    keys = list(rows[0])
    fmt = lambda v: "" if v is None else (f"[{v[0]:.3f}, {v[1]:.3f}]" if isinstance(v, list) else str(v))
    return ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + \
           ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    test = load(C3 / "test.jsonl")
    res = {
        "length_control": length_control(test),
        "data_quality": data_quality(load(C3 / "train.jsonl") + test),
        "error_rates": error_rates(test),
        "translation_sensitivity": translation_sensitivity(test),
        "length_matched_auc": length_matched_auc(test),
        "near_dup_sensitivity": near_dup_sensitivity(test),
        "settings": {"near_equal_chars": NEAR_EQUAL, "bootstrap": pa.N_BOOT, "seed": pa.SEED},
    }
    nd = res["near_dup_sensitivity"]
    a.out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# e7 checks (reviewer-bot follow-ups)", "",
          "Test pairs for reporting only (D-041). Paired accuracy = share of (prompt, generator) pairs "
          "where the E answer gets the higher P(en_suffix); 95% CI by bootstrap over pairs. "
          f"near_equal = answer lengths within {NEAR_EQUAL} characters.", "",
          "## 1. Length control (test)", ""] + table(res["length_control"]) + \
         ["", "## 2. Data quality, all kept answers (train + test)", "",
          "`refusal_heuristic` is a regex on refusal openers, not a classifier. "
          "`exact_dup_across_prompts`: answer text also given to another prompt.", ""] + \
         table(res["data_quality"]) + \
         ["", "## 3. Paired errors of the joint DictaBERT on the whole test set", ""] + table(res["error_rates"]) + \
         ["", "## 4. Translation sensitivity (test): prompts whose Hebrew translation kept Latin words", ""] + \
         table(res["translation_sensitivity"]) + \
         ["", "## 5. Length-matched AUC: all models on the same pairs", "",
          "Pairs whose E and H answers differ by at most `tolerance` characters; per-generator models; "
          "`minus_artifacts` = paired bootstrap AUC difference against artifacts_lr on the same answers.", ""] + \
         table(res["length_matched_auc"]) + \
         ["", "## 6. Near-duplicate sensitivity", "",
          f"Test prompts with a near-duplicate train prompt (d2 rule: answers of one generator with embedding "
          f"cosine >= {nd['threshold']}): {nd['prompt_pairs']} prompt pairs, {nd['test_prompts_dropped']} test "
          "prompts dropped.", ""] + table(nd["results"]) + [""]
    a.out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print(a.out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
