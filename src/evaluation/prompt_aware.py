"""f12 and f13: a detector that also sees the prompt, and a classifier on e5 embeddings.

**Train only.** This script never opens the c3 test file; every score is out of fold on the fixed
c3 folds (by prompt id). Feature sets, one logistic regression per generator:
  surface    the 12 surface features of d3 (the baseline)
  echo       overlap between the answer and the Hebrew version of the prompt
  llr        log p(answer | English prompt) - log p(answer | Hebrew prompt) under untrained
             Qwen2.5-0.5B, in total and per answer token
  f12        surface + echo + llr
  e5 (f13)   multilingual-e5-base embedding of the answer (d2); it does not see the prompt
  f12+e5     all of them

f12 assumes that the prompt is known in both languages, so it is a different setting from the
answer-only detectors. Every answer gets the same two prompts whatever its label, so the input
does not reveal which one was sent.

Rules, fixed before the first run of this script (an earlier one-off trial on train is in
`docs/PROGRESS.md`, 2026-12-30): f12 and e5 are the two detectors of the tasks and f12+e5 is the
combination; the other sets only show where the signal comes from. The regularisation of the sets
with e5 (768 features) is chosen inside each training part, by AUC over its own folds.
Checks: labels swapped at random within prompts (should give 0.5), and length-matched AUC.

    python -m src.evaluation.prompt_aware --out results/metrics/f12_f13_detectors
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import detectability as d
from src.evaluation import perplexity as px
from src.evaluation import pilot_analysis as pa
from src.evaluation.baselines import by_task, labels, load
from src.evaluation.diversity import load_or_embed, tokenize
from src.evaluation.dpo_analysis import TOLERANCE, matched_auc

TRAIN = Path("data/processed/c3/train.jsonl")
PROMPTS = Path("data/processed/c2_inputs.jsonl")
SETS = {"surface": ("surface",), "echo": ("echo",), "llr": ("llr",), "f12": ("surface", "echo", "llr"),
        "e5": ("e5",), "f12+e5": ("surface", "echo", "llr", "e5")}
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
N_SHUFFLES = 10


def echo_features(answer: str, prompt_he: str) -> list[float]:
    """Share of the prompt's words found in the answer, and character 4-gram overlap both ways
    (4-grams also catch a word with a Hebrew prefix such as ha- or be-)."""
    words, prompt_words = set(tokenize(answer)), set(tokenize(prompt_he))
    grams = lambda ws: {w[i:i + 4] for w in ws for i in range(max(1, len(w) - 3))}
    a, p = grams(words), grams(prompt_words)
    share = lambda x, y: len(x & y) / max(1, len(y))
    return [share(words, prompt_words), share(a, p), share(p, a)]


def conditional_logprobs(pairs: list[tuple[str, str]], tokenizer, model, batch_size: int = 4) -> list[tuple[float, int]]:
    """(log p(answer | prompt), answer tokens) per pair = log p(prompt + answer) - log p(prompt)."""
    contexts = sorted({p + "\n" for p, _ in pairs})
    joined = [p + "\n" + a for p, a in pairs]
    ids = {c: tokenizer(c)["input_ids"] for c in contexts}
    for (p, _), text in zip(pairs, joined):
        c = ids[p + "\n"]
        if tokenizer(text)["input_ids"][:len(c)] != c:
            raise ValueError(f"the prompt is not a token prefix of prompt + answer: {text[:80]!r}")
    losses = px.answer_losses(contexts + joined, tokenizer, model, batch_size)
    total = {c: (loss * n, n) for c, (loss, n) in zip(contexts, losses)}
    out = []
    for (p, _), (loss, n) in zip(pairs, losses[len(contexts):]):
        ctx, n_ctx = total[p + "\n"]
        out.append((ctx - loss * n, n - n_ctx))
    return out


def load_default():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(px.MODEL, dtype=torch.float32).to(device).eval()
    return AutoTokenizer.from_pretrained(px.MODEL), model


def cached_llr(rows: list[dict], path: Path, load_model=load_default) -> np.ndarray:
    """[total, per token] log-likelihood ratio (English minus Hebrew prompt) per answer."""
    if not path.exists():
        sent = {(r["prompt_id"], r["condition"]): r["prompt_text"] for r in rows}
        tokenizer, model = load_model()
        pairs = [(sent[(r["prompt_id"], c)], r["response"]) for c in (pa.POSITIVE, pa.NEGATIVE) for r in rows]
        result = conditional_logprobs(pairs, tokenizer, model)
        with path.open("w", encoding="utf-8") as f:
            for r, (en, n), (he, _) in zip(rows, result, result[len(rows):]):
                f.write(json.dumps({"sample_id": r["sample_id"], "tokens": n, "logp_given_en": round(en, 4),
                                    "logp_given_he": round(he, 4)}) + "\n")
    saved = {s["sample_id"]: s for s in load(path)}
    if set(saved) != {r["sample_id"] for r in rows}:
        raise ValueError(f"{path} does not match the train answers; delete it and run again")
    diff = np.array([saved[r["sample_id"]]["logp_given_en"] - saved[r["sample_id"]]["logp_given_he"] for r in rows])
    return np.c_[diff, diff / np.array([saved[r["sample_id"]]["tokens"] for r in rows])]


def fit_predict(x, y, folds, x_new, tune: bool) -> np.ndarray:
    """LR on standardised features. `folds` are those of the training part, used only to choose C."""
    def predict(c, a, b, new):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        return model.fit(a, b).predict_proba(new)[:, 1]

    def inner_auc(c):
        return np.mean([roc_auc_score(y[folds == f], predict(c, x[folds != f], y[folds != f], x[folds == f]))
                        for f in np.unique(folds)])
    return predict(max(C_GRID, key=inner_auc) if tune else 1.0, x, y, x_new)


def oof_scores(x: np.ndarray, y: np.ndarray, folds: np.ndarray, tune: bool) -> np.ndarray:
    out = np.zeros(len(y))
    for f in np.unique(folds):
        tr = folds != f
        out[~tr] = fit_predict(x[tr], y[tr], folds[tr], x[~tr], tune)
    return out


def swap_within_prompts(rows: list[dict], y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    flip = {p: rng.random() < 0.5 for p in sorted({r["prompt_id"] for r in rows})}
    return np.array([1 - v if flip[r["prompt_id"]] else v for r, v in zip(rows, y)])


def analyse(rows: list[dict], blocks: dict[str, np.ndarray], sets: dict = SETS,
            base: str = "surface") -> tuple[dict, dict]:
    """Report and out-of-fold scores for the answers of one generator. `base` is the first of `sets`."""
    y, folds = labels(rows), np.array([r["fold"] for r in rows])
    ids = [r["sample_id"] for r in rows]
    lengths = d.by_prompt(rows, {r["sample_id"]: len(r["response"]) for r in rows})
    report, scores = {}, {}
    for name, parts in sets.items():
        x, tune = np.hstack([blocks[p] for p in parts]), "e5" in parts
        s = scores[name] = oof_scores(x, y, folds, tune)
        pairs = d.by_prompt(rows, dict(zip(ids, s)))
        auc, boot = d.bootstrap(pairs, sorted(pairs))
        rng = np.random.default_rng(d.SEED)
        null = []
        for _ in range(N_SHUFFLES):
            fake = swap_within_prompts(rows, y, rng)
            null.append(float(roc_auc_score(fake, oof_scores(x, fake, folds, tune))))
        matched, matched_ci = matched_auc(pairs, lengths, TOLERANCE)
        report[name] = {"auc": auc, "ci95": d.interval(boot), "n_prompts": len(pairs),
                        "fold_auc": [float(roc_auc_score(y[folds == f], s[folds == f])) for f in np.unique(folds)],
                        "matched": {"auc": matched, "ci95": matched_ci},
                        "shuffled": {"mean": float(np.mean(null)), "min": min(null), "max": max(null)},
                        "by_task_type": by_task(rows, s)}
        if name != base:
            report[name][f"vs_{base}"] = d.difference(pairs, d.by_prompt(rows, dict(zip(ids, scores[base]))))
        print(f"{rows[0]['generator']} {name}: {auc:.3f}", flush=True)
    return report, scores


def to_markdown(report: dict) -> str:
    cell = lambda x: f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
    md = ["# Prompt-aware detector (f12) and e5 classifier (f13): train only", "",
          "Out-of-fold scores on the c3 train part; **the test set was not used**. Definitions and rules: "
          "docstring of `src/evaluation/prompt_aware.py`. AUC with 95% bootstrap intervals over prompts; `Holm` = p "
          "corrected for all feature sets and both generators. `echo`, `llr` and `f12` see the prompt in both "
          "languages; `surface` and `e5` see the answer only.", "",
          f"| generator | features | AUC | minus surface [95% CI] | Holm p | length-matched AUC (within {TOLERANCE} "
          "characters) | labels swapped: mean (range) |", "|---|---|---|---|---|---|---|"]
    for g, sets in report.items():
        for name, r in sets.items():
            v, s = r.get("vs_surface"), r["shuffled"]
            diff = f"{v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p_holm']:.3f}" if v else "- | -"
            md.append(f"| {g} | {name} | {cell(r)} | {diff} | {cell(r['matched'])} | "
                      f"{s['mean']:.3f} ({s['min']:.3f} to {s['max']:.3f}) |")
    md += ["", "## AUC by task type", "", "| generator | features | task type | AUC |", "|---|---|---|---|"]
    md += [f"| {g} | {n} | {t} | {cell(x)} |" for g, sets in report.items() for n, r in sets.items()
           for t, x in r["by_task_type"].items()]
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    out = ap.parse_args().out
    rows = load(TRAIN)
    prompt_he = {p["prompt_id"]: p["prompt_he"] for p in load(PROMPTS)}
    blocks = {"surface": np.array([pa.artifact_features(r["response"]) for r in rows]),
              "echo": np.array([echo_features(r["response"], prompt_he[r["prompt_id"]]) for r in rows]),
              "llr": cached_llr(rows, d.PRED / "f12_llr_train.jsonl"),
              "e5": load_or_embed(pd.DataFrame(rows))}
    report = {}
    with (d.PRED / f"{out.name}_train_oof.jsonl").open("w", encoding="utf-8") as f:
        for g in d.GENS:
            at = [i for i, r in enumerate(rows) if r["generator"] == g]
            held = [rows[i] for i in at]
            report[g], scores = analyse(held, {k: v[at] for k, v in blocks.items()})
            for i, r in enumerate(held):
                f.write(json.dumps({k: r[k] for k in ("sample_id", "generator", "prompt_id", "task_type", "condition",
                                                      "fold")} | {n: round(float(s[i]), 6) for n, s in scores.items()})
                        + "\n")
    d.add_holm([r["vs_surface"] for sets in report.values() for r in sets.values() if "vs_surface" in r])
    out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = to_markdown(report)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
