"""f2: does the DPO-trained model add anything beyond length and the surface features? Fold 0 only.

Reads the scores of `src/training/dpo_c3.py` (trained on folds 1-4, scored on fold 0 of train); the
test set is not used. Three views: AUC next to the simple methods with paired differences, AUC over
E/H pairs of similar length, and logistic regression with and without the DPO score (5-fold
cross-validation inside fold 0, grouped by prompt). `dpo_per_token` divides the score by the number of
tokens; it was added after seeing the correlation with length. p-values are not corrected.

    python -m src.evaluation.dpo_analysis --out results/metrics/f2_dpo_fold0.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import detectability as d
from src.evaluation import e8_checks as e8
from src.evaluation import pilot_analysis as pa
from src.evaluation.baselines import labels, load

PAIRS = [("dpo", "artifacts_lr"), ("dpo", "length_lr"), ("dpo", "tfidf_char_lr"), ("dpo", "perplexity"),
         ("dpo_per_token", "artifacts_lr"), ("cv_length+dpo", "cv_length"), ("cv_surface+dpo", "cv_surface")]
TOLERANCE = 10  # characters, the primary tolerance of e7 and e8


def matched_auc(pairs: dict, lengths: dict, tol: float) -> tuple[float, list[float]]:
    """AUC over (E, H) answers of any two prompts whose lengths differ by at most `tol`."""
    prompts = sorted(pairs)
    (e, h), (le, lh) = (np.array([x[p] for p in prompts]).T for x in (pairs, lengths))
    near = np.abs(le[:, None] - lh[None, :]) <= tol
    win = ((e[:, None] > h[None, :]) + 0.5 * (e[:, None] == h[None, :])) * near
    n = len(prompts)
    w = np.random.default_rng(d.SEED).multinomial(n, np.full(n, 1 / n), size=d.N_BOOT).astype(float)
    return float(win.sum() / near.sum()), d.interval(((w @ win) * w).sum(1) / ((w @ near) * w).sum(1))


def analyse(rows: list[dict], gen: str, log_ppl: dict, tokens: dict) -> list[str]:
    held = [r for r in rows if r["fold"] == 0]
    ids, texts = [r["sample_id"] for r in held], [r["response"] for r in held]
    scores = {m: d.fold0_scores(m, rows, gen, log_ppl)
              for m in ("dpo", "length_lr", "artifacts_lr", "tfidf_char_lr", "perplexity")}
    assert set(scores["dpo"]) == set(ids), "the DPO scores are not of fold 0"
    scores["dpo_per_token"] = {i: s / tokens[i] for i, s in scores["dpo"].items()}

    def cv(x):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        p = cross_val_predict(model, x, labels(held), cv=GroupKFold(5), groups=[r["prompt_id"] for r in held],
                              method="predict_proba")
        return dict(zip(ids, p[:, 1]))
    dpo = np.array([[scores["dpo"][i], scores["dpo_per_token"][i]] for i in ids])
    for name, model in (("cv_length", "length_lr"), ("cv_surface", "artifacts_lr")):
        x = e8.features(model, texts)
        scores[name], scores[name + "+dpo"] = cv(x), cv(np.c_[x, dpo])

    pairs = {m: d.by_prompt(held, s) for m, s in scores.items()}
    length = {i: float(len(t)) for i, t in zip(ids, texts)}
    by_length = d.by_prompt(held, length)
    ci = lambda x, sign="": f"[{x[0]:{sign}.3f}, {x[1]:{sign}.3f}]"
    md = [f"## {gen}", "", f"| score | AUC [95% CI] | Spearman with length | AUC, lengths within {TOLERANCE} characters |",
          "|---|---|---|---|"]
    for m, p in pairs.items():
        auc, boot = d.bootstrap(p, sorted(p))
        rho = spearmanr([scores[m][i] for i in ids], [length[i] for i in ids]).statistic
        near, near_ci = matched_auc(p, by_length, TOLERANCE)
        matched = "" if m.startswith("cv") else f"{near:.3f} {ci(near_ci)}"
        md.append(f"| {m} | {auc:.3f} {ci(d.interval(boot))} | {rho:+.2f} | {matched} |")
    md += ["", "| difference in AUC | [95% CI] | p |", "|---|---|---|"]
    for a, b in PAIRS:
        r = d.difference(pairs[a], pairs[b])
        md.append(f"| {a} minus {b} | {r['diff']:+.3f} {ci(r['ci95'], '+')} | {r['p']:.3f} |")
    return md + [""]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ppl = load(d.PRED / "f11_perplexity_scores.jsonl")
    log_ppl, tokens = ({r["sample_id"]: r[k] for r in ppl} for k in ("log_ppl", "tokens"))
    train = load(e8.C3 / "train.jsonl")
    md = ["# DPO-like training on fold 0 of train (f2)", "",
          "Definitions: docstring of `src/evaluation/dpo_analysis.py`. One seed, 240 prompts per generator, "
          "p-values not corrected. The test set was not used.", ""]
    for g in d.GENS:
        md += analyse([r for r in train if r["generator"] == g], g, log_ppl, tokens)
    args.out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
