"""f11: does the perplexity of an answer separate E (en_suffix) from H (he_prompt)?

The lecturer's suggestion of 2026-12-16 (`docs/LECTURER_SPEC.md`): score every c3 answer with
an untrained causal LM (Qwen/Qwen2.5-0.5B). Perplexity = exp(mean loss per token); as in his
code, the model sees only the answer, and the first token has no context so it is not scored.

Per generator, and pooled ("joint"):
  1. distribution per condition, and the paired difference in log perplexity (E - H) between
     the two answers to one prompt (bootstrap CI over prompts, Wilcoxon signed-rank);
  2. AUC of perplexity as a score. Nothing is trained; the only choice is the direction
     (is E higher or lower?), and it is made on train. Test is for reporting only (D-041);
  3. length: Spearman correlation with answer length, and the length-matched AUC of e8.

    python -m src.evaluation.perplexity --out results/metrics/f11_perplexity

Answer scores are cached in `results/predictions/<out>_scores.jsonl`; delete it to recompute.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from src.evaluation import pilot_analysis as pa
from src.evaluation.baselines import by_task, labels, load, paired_auc_diff, split_by_generator
from src.evaluation.e8_checks import C3, OLD, PRED, caliper_auc, old_scores, table

MODEL = "Qwen/Qwen2.5-0.5B"


def answer_losses(texts: list[str], tokenizer, model, batch_size: int = 4) -> list[tuple[float, int]]:
    """(mean loss per scored token, scored tokens) per text; padding is masked out."""
    import torch

    ids = [tokenizer(t)["input_ids"] for t in texts]
    if min(map(len, ids)) < 2:
        raise ValueError("an answer has fewer than 2 tokens, so its perplexity is undefined")
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out: list = [None] * len(ids)
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        width = max(len(ids[i]) for i in batch)
        x = torch.tensor([ids[i] + [0] * (width - len(ids[i])) for i in batch], device=model.device)
        mask = torch.tensor([[1] * len(ids[i]) + [0] * (width - len(ids[i])) for i in batch],
                            device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=x, attention_mask=mask).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")
        n = mask[:, 1:].sum(1)
        values = ((loss * mask[:, 1:]).sum(1) / n).tolist()
        if not np.isfinite(values).all():
            raise ValueError("the model returned a non-finite loss (half-precision overflow?)")
        for i, value, count in zip(batch, values, n.tolist()):
            out[i] = (value, count)
        del logits, loss
        if model.device.type == "mps":
            torch.mps.empty_cache()  # batch shapes vary, so the cache would outgrow 16 GB of memory
        if start // batch_size % 50 == 0:
            print(f"scored {start + len(batch)}/{len(order)} answers", file=sys.stderr, flush=True)
    return out


def cached_losses(rows: list[dict], path: Path) -> dict[str, float]:
    if not path.exists():
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
        result = answer_losses([r["response"] for r in rows], tokenizer, model)
        with path.open("w", encoding="utf-8") as f:
            for r, (value, n) in zip(rows, result):
                f.write(json.dumps({"sample_id": r["sample_id"], "generator": r["generator"],
                                    "split": r["split"], "condition": r["condition"], "tokens": n,
                                    "log_ppl": round(value, 6),
                                    "perplexity": round(float(np.exp(value)), 4)}) + "\n")
    saved = {s["sample_id"]: s["log_ppl"] for s in load(path)}
    if set(saved) != {r["sample_id"] for r in rows}:
        raise ValueError(f"{path} does not match the c3 answers; delete it and run again")
    return saved


def paired_difference(rows: list[dict], log_ppl: np.ndarray) -> dict:
    """Mean over prompts of log perplexity E - H (pooled rows: averaged over generators first)."""
    cells: dict = {}
    for r, v in zip(rows, log_ppl):
        cells.setdefault(r["prompt_id"], {}).setdefault(r["condition"], []).append(v)
    d = np.array([np.mean(c[pa.POSITIVE]) - np.mean(c[pa.NEGATIVE]) for c in cells.values()])
    rng = np.random.default_rng(pa.SEED)
    lo, hi = np.percentile(rng.choice(d, size=(pa.N_BOOT, len(d))).mean(axis=1), [2.5, 97.5])
    return {"mean": float(d.mean()), "ci95": [float(lo), float(hi)],
            "share_e_higher": float(np.mean(d > 0)), "p": float(wilcoxon(d).pvalue)}


def analyse(train: list[dict], test: list[dict], tr: np.ndarray, te: np.ndarray) -> tuple[dict, np.ndarray]:
    """Report for one generator, and the oriented test scores (higher = more likely E)."""
    sign = 1 if roc_auc_score(labels(train), tr) >= 0.5 else -1
    report = {"direction": "E higher" if sign == 1 else "E lower"}
    for split, rows, v in (("train", train, tr), ("test", test, te)):
        y = labels(rows)
        report[split] = {
            "median_ppl_E": float(np.exp(np.median(v[y == 1]))),
            "median_ppl_H": float(np.exp(np.median(v[y == 0]))),
            "paired": paired_difference(rows, v), "auc": pa.auc_with_ci(rows, sign * v),
            "spearman_length": float(spearmanr(v, [len(r["response"]) for r in rows]).statistic)}
    report["test"]["by_task_type"] = by_task(test, sign * te)
    return report, sign * te


def to_markdown(report: dict, caliper: list[dict]) -> str:
    cell = lambda x: f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
    md = ["# Perplexity (f11)", "",
          f"Model `{MODEL}`, not trained. E = `{pa.POSITIVE}`, H = `{pa.NEGATIVE}`. The direction of the "
          "score is chosen on train; test is for reporting only (D-041).", "",
          "| generator | split | median E | median H | log-ppl E - H [95% CI] | E higher | Wilcoxon p | "
          "Spearman with length |", "|---|---|---|---|---|---|---|---|"]
    for g, r in report.items():
        for s in ("train", "test"):
            x, d = r[s], r[s]["paired"]
            md.append(f"| {g} | {s} | {x['median_ppl_E']:.2f} | {x['median_ppl_H']:.2f} | {d['mean']:+.3f} "
                      f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | {d['share_e_higher']:.1%} | "
                      f"{d['p']:.2g} | {x['spearman_length']:+.3f} |")
    md += ["", "## AUC", "", "| generator | direction (train) | train AUC [95% CI] | test AUC [95% CI] | "
           "test paired accuracy |", "|---|---|---|---|---|"]
    md += [f"| {g} | {r['direction']} | {cell(r['train']['auc'])} | {cell(r['test']['auc'])} | "
           f"{r['test']['auc']['paired_accuracy']:.3f} |" for g, r in report.items()]
    md += ["", "## Perplexity minus earlier models (test, paired bootstrap over prompts)", "",
           "| generator | model | diff [95% CI] | p |", "|---|---|---|---|"]
    md += [f"| {g} | {m} | {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p']:.3f} |"
           for g, r in report.items() for m, v in r["vs"].items()]
    md += ["", "## Test AUC by task type", "", "| generator | task type | AUC [95% CI] |", "|---|---|---|"]
    md += [f"| {g} | {t} | {cell(x)} |" for g, r in report.items()
           for t, x in r["test"]["by_task_type"].items()]
    md += ["", "## Length-matched AUC (test)", "",
           "Only (E, H) pairs whose lengths differ by at most `tolerance` characters; method in `e8_checks.md`.",
           ""] + table(caliper)
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    out = ap.parse_args().out
    train, test = load(C3 / "train.jsonl"), load(C3 / "test.jsonl")
    log_ppl = cached_losses(train + test, PRED / f"{out.name}_scores.jsonl")
    values = lambda rows: np.array([log_ppl[r["sample_id"]] for r in rows])

    train_by, test_by = split_by_generator(train), split_by_generator(test)
    report, scores = {}, {}
    for g in train_by:
        report[g], scores[(g, "perplexity")] = analyse(train_by[g], test_by[g],
                                                       values(train_by[g]), values(test_by[g]))
        length = {p["sample_id"]: p["score_en_suffix"]
                  for p in load(PRED / f"e8_checks_length_lr_{g}_test.jsonl")}
        scores[(g, "length_lr")] = np.array([length[r["sample_id"]] for r in test_by[g]])
        others = {m: old_scores(test_by[g], m, g) for m in OLD} | {"length_lr": scores[(g, "length_lr")]}
        report[g]["vs"] = {m: paired_auc_diff(test_by[g], scores[(g, "perplexity")], s)
                           for m, s in others.items()}
    caliper = [r for r in caliper_auc(test, scores) if r["model"] in ("perplexity", "length_lr", "dictabert")]
    out.with_suffix(".json").write_text(json.dumps(
        {"model": MODEL, "results": report, "caliper_auc": caliper}, indent=1), encoding="utf-8")
    md = to_markdown(report, caliper)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
