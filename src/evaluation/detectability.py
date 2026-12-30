"""f7: all methods on the same test answers, statistical tests, one detectability score per generator.

Rules, fixed on 2026-12-30 before the f1, f2 and f3 results were known (the d4 DictaBERT run was):
  - Detectability score of a generator = test AUC of ONE method, the same for both generators:
    the one with the highest mean AUC on fold 0 of train (trained on folds 1-4). Test AUCs never
    choose the method; the best test AUC per generator would be too optimistic.
  - Test 1, does a method beat chance (AUC 0.5)? Test 2, does it differ from the 12 surface
    features (`artifacts_lr`, main hypothesis of D-046: a gain of at least 0.05)? Both use a paired
    bootstrap over prompts. Holm correction over all methods and generators, per test.
  - McNemar (exact) against `artifacts_lr`, per prompt: a method is right if it scores the E answer
    above the H answer to the same prompt (a tie is wrong). The prompt is the unit because the two
    answers to one prompt are not independent.
  - Do the two generators differ in detectability? Same bootstrap, on the shared prompts.

A method whose files are missing is listed and skipped, so this runs again unchanged as results
arrive. DictaBERT is the run with the d4 seed; mean and SD over seeds are in the f1 report.

    python -m src.evaluation.detectability --out results/metrics/f7_detectability
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from src.evaluation import e8_checks as e8
from src.evaluation import pilot_analysis as pa
from src.evaluation import pilot_figures as pf
from src.evaluation.baselines import labels, load

PRED, DPO = Path("results/predictions"), Path("results/experiment_logs/f2_dpo")
GENS = ("gpt-5-mini", "nemotron")
BASELINE = "artifacts_lr"
N_BOOT = 10_000
SEED = pa.SEED
# method: (label, test scores, fold-0 scores). Fold-0 scores of the baselines are computed here.
# The f2 and f3 names are the ones we expect; a judge without training has no fold-0 file.
METHODS = {
    "length_lr": ("Length only + LR", "e8_checks_length_lr_{g}_test.jsonl", None),
    "artifacts_lr": ("12 surface features + LR", "d3_baselines_artifacts_lr_{g}_test.jsonl", None),
    "tfidf_char_lr": ("TF-IDF characters + LR", "d3_baselines_tfidf_char_lr_{g}_test.jsonl", None),
    "tfidf_word_lr": ("TF-IDF words + LR", "d3_baselines_tfidf_word_lr_{g}_test.jsonl", None),
    "perplexity": ("Perplexity, untrained Qwen", None, None),
    "dictabert": ("DictaBERT, fine-tuned", f"f1_dictabert_{{g}}_test_seed{SEED}.jsonl",
                  f"f1_dictabert_{{g}}_fold0_seed{SEED}.jsonl"),
    "dpo": ("Qwen, DPO-like training", DPO / "{g}_final_scores.jsonl", DPO / "{g}_lr1e-05_ep3_fold0_scores.jsonl"),
    "llm_zero_shot": ("Gemini judge, zero-shot", "f3_gemini_zero_shot_{g}_test.jsonl", None),
    "llm_few_shot": ("Gemini judge, few-shot", "f3_gemini_few_shot_{g}_test.jsonl", None),
}
TRAINED_HERE = ("length_lr", "artifacts_lr", "tfidf_char_lr", "tfidf_word_lr")


def read_scores(name: str | Path | None, gen: str) -> dict[str, float] | None:
    if name is None:
        return None
    path = Path(str(name).format(g=gen))
    path = path if path.parent != Path(".") else PRED / path
    return {r["sample_id"]: r["score_en_suffix"] for r in load(path)} if path.exists() else None


def perplexity_scores(fit: list[dict], held: list[dict], log_ppl: dict[str, float]) -> dict[str, float]:
    sign = 1 if roc_auc_score(labels(fit), [log_ppl[r["sample_id"]] for r in fit]) >= 0.5 else -1
    return {r["sample_id"]: sign * log_ppl[r["sample_id"]] for r in held}


def fold0_scores(method: str, train: list[dict], gen: str, log_ppl: dict) -> dict[str, float] | None:
    fit, held = [r for r in train if r["fold"] != 0], [r for r in train if r["fold"] == 0]
    if method == "perplexity":
        return perplexity_scores(fit, held, log_ppl)
    if method not in TRAINED_HERE:
        return read_scores(METHODS[method][2], gen)
    predict = e8.fit_predict if method == "length_lr" else pa.fit_predict
    s = predict(method, [r["response"] for r in fit], labels(fit), [r["response"] for r in held])
    return {r["sample_id"]: float(v) for r, v in zip(held, s)}


def by_prompt(rows: list[dict], scores: dict[str, float]) -> dict[str, tuple[float, float]]:
    """prompt id -> (score of the E answer, score of the H answer), only prompts with both."""
    cells: dict = {}
    for r in rows:
        if r["sample_id"] in scores:
            cells.setdefault(r["prompt_id"], {})[r["condition"]] = scores[r["sample_id"]]
    return {p: (c[pa.POSITIVE], c[pa.NEGATIVE]) for p, c in cells.items() if len(c) == 2}


def bootstrap(pairs: dict, prompts: list[str]) -> tuple[float, np.ndarray]:
    """AUC and its bootstrap over `prompts`; the same list always gives the same resamples."""
    e, h = np.array([pairs[p] for p in prompts]).T
    win = (e[:, None] > h[None, :]) + 0.5 * (e[:, None] == h[None, :])
    n = len(prompts)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(float)
    return float(win.mean()), ((w @ win) * w).sum(axis=1) / n ** 2


def interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def p_value(diffs: np.ndarray) -> float:
    return float(min(1.0, 2 * (min((diffs <= 0).sum(), (diffs >= 0).sum()) + 1) / (len(diffs) + 1)))


def difference(a: dict, b: dict) -> dict:
    """AUC(a) - AUC(b) on the prompts that both have."""
    prompts = sorted(a.keys() & b.keys())
    (pa_, ba), (pb, bb) = bootstrap(a, prompts), bootstrap(b, prompts)
    return {"diff": pa_ - pb, "ci95": interval(ba - bb), "p": p_value(ba - bb), "n_prompts": len(prompts)}


def mcnemar(a: dict, b: dict) -> dict:
    prompts = a.keys() & b.keys()
    only_a = sum(a[p][0] > a[p][1] and not b[p][0] > b[p][1] for p in prompts)
    only_b = sum(b[p][0] > b[p][1] and not a[p][0] > a[p][1] for p in prompts)
    n = only_a + only_b
    return {"only_method": only_a, "only_baseline": only_b,
            "p": float(binomtest(only_a, n).pvalue) if n else 1.0}


def add_holm(tests: list[dict]) -> None:
    """Writes p_holm next to p in every test of one family."""
    running = 0.0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        running = max(running, min(1.0, (len(tests) - i) * t["p"]))
        t["p_holm"] = running


def analyse(train: list[dict], test: list[dict], log_ppl: dict[str, float]) -> dict:
    results, missing, fold0 = {}, [], {}
    for method, (_, test_name, _) in METHODS.items():
        cells = {}
        for g in GENS:
            fit, held = ([r for r in rows if r["generator"] == g] for rows in (train, test))
            scores = perplexity_scores(fit, held, log_ppl) if method == "perplexity" else read_scores(test_name, g)
            if scores is not None:
                cells[g] = by_prompt(held, scores)
            val = fold0_scores(method, fit, g, log_ppl)
            if val is not None:
                pairs = by_prompt(fit, val)
                fold0.setdefault(method, {})[g] = bootstrap(pairs, sorted(pairs))[0]
        if len(cells) == len(GENS):
            results[method] = cells
        else:
            missing.append(method)

    report: dict = {"methods": {}, "missing_on_test": missing, "fold0_auc": fold0}
    for m, cells in results.items():
        report["methods"][m] = {}
        for g, pairs in cells.items():
            auc, boot = bootstrap(pairs, sorted(pairs))
            r = {"auc": auc, "ci95": interval(boot), "n_prompts": len(pairs),
                 "vs_chance": {"p": p_value(boot - 0.5)}}
            if m != BASELINE:
                r["vs_baseline"] = difference(pairs, results[BASELINE][g])
                r["mcnemar"] = mcnemar(pairs, results[BASELINE][g])
            report["methods"][m][g] = r
    every = [r for cells in report["methods"].values() for r in cells.values()]
    for test_name in ("vs_chance", "vs_baseline", "mcnemar"):
        add_holm([r[test_name] for r in every if test_name in r])

    ready = [m for m in results if len(fold0.get(m, {})) == len(GENS)]
    chosen = max(ready, key=lambda m: np.mean(list(fold0[m].values())))
    report["score"] = {"method": chosen, "scores": {g: {k: report["methods"][chosen][g][k] for k in ("auc", "ci95")}
                                                    for g in GENS},
                       "nemotron_minus_gpt": difference(results[chosen]["nemotron"], results[chosen]["gpt-5-mini"]),
                       "provisional": any(m not in ready for m in ("dictabert", "dpo"))}
    return report


def to_markdown(report: dict) -> str:
    label = lambda m: METHODS[m][0]
    ci = lambda x, sign="": f"[{x[0]:{sign}.3f}, {x[1]:{sign}.3f}]"
    p = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"
    s, d = report["score"], report["score"]["nemotron_minus_gpt"]
    md = ["# Statistical tests and detectability score (f7)", "",
          "Rules and definitions: docstring of `src/evaluation/detectability.py`, fixed before the f1 to f3 "
          "results. All intervals are 95% bootstrap intervals over prompts; `Holm` = p corrected for all methods "
          "and both generators.", ""]
    if report["missing_on_test"]:
        md += ["**Not available yet:** " + ", ".join(label(m) for m in report["missing_on_test"]) + ".", ""]
    md += ["## Detectability score" + (" (provisional: DictaBERT or DPO is not in yet)" if s["provisional"] else ""), "",
           f"Method chosen on fold 0 of train: **{label(s['method'])}**. Score = its test AUC.", "",
           "| generator | score [95% CI] |", "|---|---|"]
    md += [f"| {g} | {x['auc']:.3f} {ci(x['ci95'])} |" for g, x in s["scores"].items()]
    md += ["", f"Nemotron minus gpt-5-mini: {d['diff']:+.3f} {ci(d['ci95'], '+')}, p {p(d['p'])}.", "",
           "| method | fold-0 AUC, gpt-5-mini | fold-0 AUC, Nemotron |", "|---|---|---|"]
    md += [f"| {label(m)} | " + " | ".join(f"{c[g]:.3f}" if g in c else "" for g in GENS) + " |"
           for m, c in report["fold0_auc"].items()]
    md += ["", "## All methods on test", "",
           "| generator | method | prompts | AUC [95% CI] | above chance, Holm p | minus surface features [95% CI] | "
           "p | Holm p | +0.05 excluded | McNemar, right only here / only baseline | Holm p |",
           "|" + "---|" * 11]
    for g in GENS:
        for m, cells in report["methods"].items():
            r = cells[g]
            row = [g, label(m), str(r["n_prompts"]), f"{r['auc']:.3f} {ci(r['ci95'])}", p(r["vs_chance"]["p_holm"])]
            if "vs_baseline" in r:
                v, n = r["vs_baseline"], r["mcnemar"]
                row += [f"{v['diff']:+.3f} {ci(v['ci95'], '+')}", p(v["p"]), p(v["p_holm"]),
                        "yes" if v["ci95"][1] < 0.05 else "no", f"{n['only_method']} / {n['only_baseline']}",
                        p(n["p_holm"])]
            else:
                row += ["baseline"] + [""] * 5
            md.append("| " + " | ".join(row) + " |")
    return "\n".join(md) + "\n"


def figure(report: dict, path: Path) -> None:
    methods = report["methods"]
    fig, ax = plt.subplots(figsize=(8, 1.6 + 0.62 * len(methods)))
    pf.style(ax)
    pf.reference_lines(ax)
    pf.dot_rows(ax, [(METHODS[m][0], cells) for m, cells in methods.items()])
    ax.get_yticklabels()[list(methods).index(report["score"]["method"])].set_fontweight("bold")
    ax.set_xlabel("Test AUC with 95% CI. Bold: the method of the detectability score", color=pf.TEXT)
    pf.legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    ap.add_argument("--figure", type=Path, default=Path("visuals/result_figures/f7_auc_by_method.png"))
    args = ap.parse_args()
    log_ppl = {r["sample_id"]: r["log_ppl"] for r in load(PRED / "f11_perplexity_scores.jsonl")}
    report = analyse(load(e8.C3 / "train.jsonl"), load(e8.C3 / "test.jsonl"), log_ppl)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")
    figure(report, args.figure)
    print(to_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
