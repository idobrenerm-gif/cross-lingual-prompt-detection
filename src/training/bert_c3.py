"""First DictaBERT run on the c3 split (task d4).

Same protocol as the d3 baselines (D-038): for each generator and for both generators
pooled ("joint"), a fresh pretrained encoder is fine-tuned on all of train and scored once
on the test set. The joint model is also scored on each generator's test subset (D-028:
the per-generator detectability number is the joint judge's score on that subset).
Each BERT model is compared with the d3 baselines on the same test answers (paired
bootstrap over prompts of the AUC difference), read from `results/predictions/`.

Train CV is skipped here (a GPU-hours cost for a number the test set already gives);
the full training with tuning is task f1.

Usage (a GPU is strongly advised; see notebooks/03_dictabert_d4_colab.ipynb):
  python -m src.training.bert_c3 --out results/metrics/d4_dictabert
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.evaluation import baselines as bl
from src.evaluation import pilot_analysis as pa
from src.training import bert_cv


def baseline_scores(rows: list[dict], gen: str, name: str, pred_dir: Path) -> np.ndarray | None:
    """d3 test scores for `rows`, aligned by sample_id; None if the file is missing."""
    path = pred_dir / f"d3_baselines_{name}_{gen}_test.jsonl"
    if not path.exists():
        return None
    by_id = {r["sample_id"]: r["score_en_suffix"] for r in bl.load(path)}
    return np.array([by_id[r["sample_id"]] for r in rows])


def evaluate(rows: list[dict], scores: np.ndarray, gen: str, pred_dir: Path) -> dict:
    res = pa.auc_with_ci(rows, scores)
    res["by_task_type"] = bl.by_task(rows, scores)
    res["vs_baselines"] = {}
    for name in bl.MODELS:
        base = baseline_scores(rows, gen, name, pred_dir)
        if base is not None:
            res["vs_baselines"][name] = bl.paired_auc_diff(rows, scores, base)
    return res


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/c3"))
    parser.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    parser.add_argument("--model", default="dicta-il/dictabert")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=pa.SEED)
    parser.add_argument("--generators", nargs="+", default=None,
                        help="subset of models to train, e.g. joint (default: all)")
    args = parser.parse_args()

    device = bert_cv.pick_device()
    print(f"device: {device}, model: {args.model}", flush=True)
    train = bl.split_by_generator(bl.load(args.data_dir / "train.jsonl"))
    test = bl.split_by_generator(bl.load(args.data_dir / "test.jsonl"))
    gens = args.generators or list(train)
    pred_dir = Path("results/predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    lengths = [len(tok(r["response"])["input_ids"]) for r in train["joint"]]
    truncated = float(np.mean(np.array(lengths) > args.max_length))
    print(f"tokens per answer: median {int(np.median(lengths))}, max {max(lengths)}, "
          f"truncated at {args.max_length}: {truncated:.1%}", flush=True)

    report = {"data_dir": str(args.data_dir), "model": args.model, "device": str(device),
              "positive_label": pa.POSITIVE, "negative_label": pa.NEGATIVE,
              "settings": {k: getattr(args, k) for k in
                           ("epochs", "lr", "batch_size", "max_length", "seed")},
              "truncated_share": round(truncated, 4), "results": {}}
    for gen in gens:
        bert_cv.set_seed(args.seed)
        t0 = time.time()
        y = bl.labels(train[gen])
        scores = bert_cv.fine_tune_and_score([r["response"] for r in train[gen]], y,
                                             [r["response"] for r in test[gen]], args, device)
        res = evaluate(test[gen], scores, gen, pred_dir)
        res["train_seconds"] = round(time.time() - t0)
        if gen == "joint":  # D-028: joint judge scored per generator
            res["by_generator"] = {}
            for g in sorted({r["generator"] for r in test[gen]}):
                idx = [i for i, r in enumerate(test[gen]) if r["generator"] == g]
                res["by_generator"][g] = evaluate([test[gen][i] for i in idx], scores[idx], g,
                                                  pred_dir)
        report["results"][gen] = res
        print(f"[{gen}] test {pa.fmt(res)} ({res['train_seconds']}s)", flush=True)
        with (pred_dir / f"{args.out.name}_{gen}_test.jsonl").open("w", encoding="utf-8") as f:
            for r, s in zip(test[gen], scores):
                f.write(json.dumps({"sample_id": r["sample_id"], "generator": r["generator"],
                                    "prompt_id": r["prompt_id"], "task_type": r["task_type"],
                                    "condition": r["condition"],
                                    "score_en_suffix": round(float(s), 6)}) + "\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    args.out.with_suffix(".md").write_text(to_markdown(report) + "\n")
    print(to_markdown(report))
    return 0


def to_markdown(report: dict) -> str:
    def cell(x):
        return f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"

    rows = []  # (trained on, scored on, result)
    for gen, r in report["results"].items():
        rows.append((gen, gen, r))
        for g, x in r.get("by_generator", {}).items():
            rows.append((gen, g, x))
    md = ["# DictaBERT on the c3 split (d4)", "",
          f"Model `{report['model']}`, label 1 = `{report['positive_label']}`, label 0 = "
          f"`{report['negative_label']}`. Trained on all of train, scored once on test. "
          f"Settings {report['settings']}, device {report['device']}, "
          f"answers truncated: {report['truncated_share']:.1%}.", "",
          "| trained on | scored on | test AUC [95% CI] | paired accuracy |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {cell(x)} | {x['paired_accuracy']:.3f} |" for a, b, x in rows]
    md += ["", "## BERT minus d3 baselines on test (paired bootstrap over prompts)", "",
           "| trained on | scored on | baseline | diff [95% CI] | p |", "|---|---|---|---|---|"]
    md += [f"| {a} | {b} | {n} | {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p']:.3f} |"
           for a, b, x in rows for n, v in x["vs_baselines"].items()]
    md += ["", "## Test AUC by task type", "", "| trained on | scored on | task type | AUC [95% CI] |",
           "|---|---|---|---|"]
    md += [f"| {a} | {b} | {t} | {cell(v)} |" for a, b, x in rows for t, v in x["by_task_type"].items()]
    return "\n".join(md)


if __name__ == "__main__":
    raise SystemExit(main())
