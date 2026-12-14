"""e8: follow-ups to the 2026-12-14 review of the interim deck, on files we already have.

1. Two more surface baselines on the c3 split, same protocol as d3 (`baselines.py`):
   - `length_lr`: logistic regression on the answer length in characters (was on slide 9 of
     the revised deck without a script in the repo);
   - `artifacts_hgb`: gradient-boosted trees (sklearn defaults, fixed seed) on the same
     12 surface features as `artifacts_lr`, to cover nonlinear use of length and format.
2. Length-matched AUC across prompts ("caliper AUC"): the AUC over all (E answer, H answer)
   pairs of one generator, from any two test prompts, whose lengths differ by at most `tol`
   characters. With no tolerance this is the ordinary AUC. Unlike the e7 check, which keeps
   only prompts whose own two answers have similar lengths (and so tend to be near-identical
   answers), every answer can take part here; only the comparisons are restricted.
   CI and model differences: bootstrap over prompts, the same resamples for every model.

Test answers are read for reporting only, not for tuning (D-041). Settings (tolerances
5 / 10 / 20, primary 10 as in e7; sklearn defaults) were fixed before looking at results.

    python -m src.evaluation.e8_checks --out results/metrics/e8_checks
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import pilot_analysis as pa
from src.evaluation.baselines import by_task, labels, load, paired_auc_diff, split_by_generator

C3 = Path("data/processed/c3")
PRED = Path("results/predictions")
GENS = ("gpt-5-mini", "nemotron")
E, H = pa.POSITIVE, pa.NEGATIVE
TOLERANCES = (5, 10, 20, None)  # characters; None = no restriction (ordinary AUC)
OLD = {  # earlier models: prediction files written by d3 and d4
    "artifacts_lr": "d3_baselines_artifacts_lr_{g}_test.jsonl",
    "tfidf_char_lr": "d3_baselines_tfidf_char_lr_{g}_test.jsonl",
    "tfidf_word_lr": "d3_baselines_tfidf_word_lr_{g}_test.jsonl",
    "dictabert": "d4_dictabert_{g}_test.jsonl",
}


def features(name: str, texts: list[str]) -> np.ndarray:
    if name == "length_lr":
        return np.array([[len(t)] for t in texts], dtype=float)
    return np.array([pa.artifact_features(t) for t in texts])


def fit_predict(name: str, train_texts, train_y, test_texts) -> np.ndarray:
    clf = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)) if name == "length_lr"
           else HistGradientBoostingClassifier(random_state=pa.SEED))
    clf.fit(features(name, train_texts), train_y)
    return clf.predict_proba(features(name, test_texts))[:, 1]


def cv_scores(rows: list[dict], name: str) -> np.ndarray:
    texts, y = [r["response"] for r in rows], labels(rows)
    folds = np.array([r["fold"] for r in rows])
    scores = np.zeros(len(rows))
    for f in np.unique(folds):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        scores[te] = fit_predict(name, [texts[i] for i in tr], y[tr], [texts[i] for i in te])
    return scores


def old_scores(rows: list[dict], model: str, gen: str) -> np.ndarray:
    s = {p["sample_id"]: p["score_en_suffix"] for p in load(PRED / OLD[model].format(g=gen))}
    return np.array([s[r["sample_id"]] for r in rows])


def new_baselines(out_name: str) -> tuple[dict, dict]:
    """Train CV and test results of the two new baselines; returns (report, test scores)."""
    train = split_by_generator(load(C3 / "train.jsonl"))
    test = split_by_generator(load(C3 / "test.jsonl"))
    report, scores = {}, {}
    for gen in train:
        report[gen] = {}
        for name in ("length_lr", "artifacts_hgb"):
            s = fit_predict(name, [r["response"] for r in train[gen]], labels(train[gen]),
                            [r["response"] for r in test[gen]])
            scores[(gen, name)] = s
            res = pa.auc_with_ci(test[gen], s)
            res["by_task_type"] = by_task(test[gen], s)
            report[gen][name] = {"train_cv": pa.auc_with_ci(train[gen], cv_scores(train[gen], name)),
                                 "test": res, "vs": {}}
            for other in OLD:
                o = old_scores(test[gen], other, gen)
                report[gen][name]["vs"][f"{other} - {name}"] = paired_auc_diff(test[gen], o, s)
            with (PRED / f"{out_name}_{name}_{gen}_test.jsonl").open("w", encoding="utf-8") as f:
                for r, v in zip(test[gen], s):
                    f.write(json.dumps({"sample_id": r["sample_id"], "generator": r["generator"],
                                        "prompt_id": r["prompt_id"], "task_type": r["task_type"],
                                        "condition": r["condition"],
                                        "score_en_suffix": round(float(v), 6)}) + "\n")
    return report, scores


def caliper_auc(test: list[dict], new: dict) -> list[dict]:
    """Length-matched AUC across prompts, per generator, tolerance and model."""
    out = []
    for gen in GENS:
        rows = [r for r in test if r["generator"] == gen]
        prompts = sorted({r["prompt_id"] for r in rows})
        pos = {p: i for i, p in enumerate(prompts)}
        n = len(prompts)
        scores = {m: old_scores(rows, m, gen) for m in OLD}
        scores |= {m: new[(gen, m)] for m in ("length_lr", "artifacts_hgb")}
        len_e, len_h = np.zeros(n), np.zeros(n)
        s_e = {m: np.zeros(n) for m in scores}
        s_h = {m: np.zeros(n) for m in scores}
        for k, r in enumerate(rows):
            i = pos[r["prompt_id"]]
            (len_e if r["condition"] == E else len_h)[i] = len(r["response"])
            for m in scores:
                (s_e if r["condition"] == E else s_h)[m][i] = scores[m][k]
        # win[m][i, j] = 1 if the E answer of prompt i outscores the H answer of prompt j
        win = {m: (s_e[m][:, None] > s_h[m][None, :]) + 0.5 * (s_e[m][:, None] == s_h[m][None, :])
               for m in scores}
        rng = np.random.default_rng(pa.SEED)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=pa.N_BOOT).astype(float)
        for tol in TOLERANCES:
            mask = np.ones((n, n)) if tol is None else (np.abs(len_e[:, None] - len_h[None, :]) <= tol)
            den = np.einsum("bi,ij,bj->b", weights, mask, weights)
            point, boot = {}, {}
            for m in scores:
                point[m] = float((mask * win[m]).sum() / mask.sum())
                boot[m] = np.einsum("bi,ij,bj->b", weights, mask * win[m], weights) / den
            for m in scores:
                lo, hi = np.percentile(boot[m], [2.5, 97.5])
                row = {"generator": gen, "tolerance": "none" if tol is None else tol, "model": m,
                       "share_of_pairs": round(float(mask.mean()), 3), "auc": round(point[m], 3),
                       "ci95": [round(float(lo), 3), round(float(hi), 3)]}
                for ref in ("artifacts_lr", "length_lr"):
                    if m == ref:
                        row[f"minus_{ref}"] = row[f"diff_ci95_{ref}"] = row[f"p_{ref}"] = None
                        continue
                    d = boot[m] - boot[ref]
                    dlo, dhi = np.percentile(d, [2.5, 97.5])
                    row[f"minus_{ref}"] = round(point[m] - point[ref], 3)
                    row[f"diff_ci95_{ref}"] = [round(float(dlo), 3), round(float(dhi), 3)]
                    row[f"p_{ref}"] = round(float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))), 3)
                out.append(row)
        # self-check: with no tolerance the caliper AUC is the ordinary AUC
        y = np.array([int(r["condition"] == E) for r in rows])
        assert abs(roc_auc_score(y, scores["dictabert"])
                   - next(r["auc"] for r in out if r["generator"] == gen and r["tolerance"] == "none"
                          and r["model"] == "dictabert")) < 1e-3
    return out


def table(rows: list[dict]) -> list[str]:
    keys = list(rows[0])
    fmt = lambda v: "" if v is None else (f"[{v[0]:.3f}, {v[1]:.3f}]" if isinstance(v, list) else str(v))
    return ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + \
           ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    base, new = new_baselines(a.out.name)
    res = {"baselines": base, "caliper_auc": caliper_auc(load(C3 / "test.jsonl"), new),
           "settings": {"tolerances": [t for t in TOLERANCES if t], "bootstrap": pa.N_BOOT, "seed": pa.SEED}}
    a.out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    cell = lambda x: f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
    md = ["# e8 checks (follow-ups to the 2026-12-14 deck review)", "",
          "Same c3 split and protocol as d3. Test answers for reporting only (D-041).", "",
          "## 1. New surface baselines", "",
          "`length_lr`: logistic regression on answer length in characters. `artifacts_hgb`: "
          "HistGradientBoostingClassifier (sklearn defaults) on the 12 `artifacts_lr` features.", "",
          "| generator | model | train CV AUC [95% CI] | test AUC [95% CI] | test paired accuracy |",
          "|---|---|---|---|---|"]
    for gen, models in base.items():
        for name, r in models.items():
            md.append(f"| {gen} | {name} | {cell(r['train_cv'])} | {cell(r['test'])} | "
                      f"{r['test']['paired_accuracy']:.3f} |")
    md += ["", "### Earlier models minus the new baselines (test, paired bootstrap over prompts)", "",
           "| generator | AUC difference | diff [95% CI] | p |", "|---|---|---|---|"]
    for gen, models in base.items():
        for name, r in models.items():
            for k, v in r["vs"].items():
                md.append(f"| {gen} | {k} | {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p']:.3f} |")
    md += ["", "### Test AUC by task type", "", "| generator | model | task type | AUC [95% CI] |", "|---|---|---|---|"]
    for gen, models in base.items():
        for name, r in models.items():
            for t, x in r["test"]["by_task_type"].items():
                md.append(f"| {gen} | {name} | {t} | {cell(x)} |")
    md += ["", "## 2. Length-matched AUC across prompts", "",
           "AUC over all (E answer, H answer) pairs of one generator, from any two test prompts, whose "
           "lengths differ by at most `tolerance` characters (`none` = ordinary AUC). `share_of_pairs` = "
           "share of all E x H pairs kept. Per-generator models. CI and differences: bootstrap over "
           "prompts, same resamples for every model.", ""] + table(res["caliper_auc"]) + [""]
    a.out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
