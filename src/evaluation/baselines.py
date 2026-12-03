"""Baselines on the c3 split (task d3): artifacts-only LR and TF-IDF + LR.

Reads `data/processed/c3/train.jsonl` and `test.jsonl` (D-038). For each generator and for
both generators pooled ("joint"), each baseline from `pilot_analysis` is:
  1. scored with grouped cross-validation on the train part, using the fixed `fold` column
     written by c3 (folds are by prompt id, so the answers to one prompt stay together);
  2. trained on the whole train part and scored once on the test set (the main result).
Metrics: ROC AUC with a bootstrap 95% CI over prompts, and paired accuracy. Test results
are also broken down by task type. Models are compared on the test set with a paired
bootstrap over prompts of the AUC difference (95% CI and two-sided p).

Usage:
  python -m src.evaluation.baselines --out results/metrics/d3_baselines
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score

from src.evaluation import pilot_analysis as pa

MODELS = ("artifacts_lr", "tfidf_char_lr", "tfidf_word_lr")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([int(r["condition"] == pa.POSITIVE) for r in rows])


def cv_scores(rows: list[dict], name: str) -> np.ndarray:
    """Out-of-fold scores over the fixed c3 folds."""
    texts = [r["response"] for r in rows]
    y = labels(rows)
    folds = np.array([r["fold"] for r in rows])
    scores = np.zeros(len(rows))
    for f in np.unique(folds):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        scores[te] = pa.fit_predict(name, [texts[i] for i in tr], y[tr], [texts[i] for i in te])
    return scores


def test_scores(train: list[dict], test: list[dict], name: str) -> np.ndarray:
    return pa.fit_predict(name, [r["response"] for r in train], labels(train),
                          [r["response"] for r in test])


def by_task(rows: list[dict], scores: np.ndarray) -> dict:
    out = {}
    for task in sorted({r["task_type"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["task_type"] == task]
        out[task] = pa.auc_with_ci([rows[i] for i in idx], scores[idx])
    return out


def paired_auc_diff(rows: list[dict], a: np.ndarray, b: np.ndarray) -> dict:
    """AUC(a) - AUC(b) on the same answers, with a paired bootstrap over prompts
    (both models are scored on each resample). p = two-sided bootstrap p-value."""
    y = labels(rows)
    groups = np.array([r["prompt_id"] for r in rows])
    uniq = np.unique(groups)
    index = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(pa.SEED)
    boot = []
    for _ in range(pa.N_BOOT):
        pick = np.concatenate([index[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(set(y[pick])) == 2:
            boot.append(roc_auc_score(y[pick], a[pick]) - roc_auc_score(y[pick], b[pick]))
    boot = np.array(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))
    return {"diff": round(float(roc_auc_score(y, a) - roc_auc_score(y, b)), 3),
            "ci95": [round(float(lo), 3), round(float(hi), 3)], "p": round(float(p), 4)}


def split_by_generator(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["generator"], []).append(r)
    out["joint"] = rows
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/c3"))
    parser.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    args = parser.parse_args()

    train = split_by_generator(load(args.data_dir / "train.jsonl"))
    test = split_by_generator(load(args.data_dir / "test.jsonl"))
    report = {"data_dir": str(args.data_dir), "positive_label": pa.POSITIVE,
              "negative_label": pa.NEGATIVE, "results": {}}
    pred_dir = Path("results/predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)

    report["comparisons"] = {}
    for gen in train:
        report["results"][gen] = {}
        test_by_model = {}
        for name in MODELS:
            cv = pa.auc_with_ci(train[gen], cv_scores(train[gen], name))
            scores = test_scores(train[gen], test[gen], name)
            test_by_model[name] = scores
            res = pa.auc_with_ci(test[gen], scores)
            res["by_task_type"] = by_task(test[gen], scores)
            report["results"][gen][name] = {"train_cv": cv, "test": res}
            print(f"[{gen}] {name}: CV {pa.fmt(cv)} | test {pa.fmt(res)}", flush=True)
            with (pred_dir / f"{args.out.name}_{name}_{gen}_test.jsonl").open("w", encoding="utf-8") as f:
                for r, s in zip(test[gen], scores):
                    f.write(json.dumps({"sample_id": r["sample_id"], "generator": r["generator"],
                                        "prompt_id": r["prompt_id"], "task_type": r["task_type"],
                                        "condition": r["condition"],
                                        "score_en_suffix": round(float(s), 6)}) + "\n")

        report["comparisons"][gen] = {
            f"{a} - {b}": paired_auc_diff(test[gen], test_by_model[a], test_by_model[b])
            for a, b in combinations(MODELS, 2)}
        for k, v in report["comparisons"][gen].items():
            print(f"[{gen}] {k}: {v}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    def cell(x):
        return f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"

    md = ["# Baselines on the c3 split (d3)", "",
          f"Label 1 = `{pa.POSITIVE}`, label 0 = `{pa.NEGATIVE}`. Train CV uses the fixed c3 folds "
          "(by prompt id); test = model trained on all of train, scored once on the held-out test set.", "",
          "| generator | model | train CV AUC [95% CI] | test AUC [95% CI] | test paired accuracy |",
          "|---|---|---|---|---|"]
    for gen, models in report["results"].items():
        for name, r in models.items():
            md.append(f"| {gen} | {name} | {cell(r['train_cv'])} | {cell(r['test'])} | "
                      f"{r['test']['paired_accuracy']:.3f} |")
    md += ["", "## Model comparisons on test (paired bootstrap over prompts)", "",
           "| generator | AUC difference | diff [95% CI] | p |", "|---|---|---|---|"]
    for gen, comps in report["comparisons"].items():
        for k, v in comps.items():
            md.append(f"| {gen} | {k} | {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p']:.3f} |")
    md += ["", "## Test AUC by task type", "", "| generator | model | task type | AUC [95% CI] |",
           "|---|---|---|---|"]
    for gen, models in report["results"].items():
        for name, r in models.items():
            for t, x in r["test"]["by_task_type"].items():
                md.append(f"| {gen} | {name} | {t} | {cell(x)} |")
    args.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
