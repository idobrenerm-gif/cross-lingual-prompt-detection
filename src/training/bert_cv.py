"""Fine-tune a Hebrew BERT judge with grouped cross-validation (first BERT run on the pilot).

For each generator (and for all generators pooled), the answers are split into folds by
prompt id, so the two answers to one source prompt are never split between train and test.
A fresh pretrained encoder (default: dicta-il/dictabert) is fine-tuned as a binary
classifier on each training fold and scores the held-out fold. The out-of-fold scores are
evaluated with the same AUC, bootstrap CI and paired accuracy as the pilot analysis.

Runs on Apple Silicon (MPS), CUDA or CPU. On a MacBook (MPS) the pilot data (800 answers)
takes minutes per generator.

Usage:
  pip install torch transformers
  python -m src.training.bert_cv --run-dir data/raw/generations/b5_pilot \
      --out results/metrics/b5_bert
  # Long answers (500 characters): use --max-length 256 --batch-size 8 on a 16 GB Mac.
  # Ablation pairing:
  python -m src.training.bert_cv \
      --run-dir data/raw/generations/b5_pilot data/raw/generations/b5_ablation \
      --negative he_prompt_no_lang --out results/metrics/b5_ablation_bert
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from src.evaluation import pilot_analysis as pa


def pick_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fine_tune_and_score(train_texts, train_y, test_texts, args, device) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

    def encode(texts):
        return tok(list(texts), truncation=True, max_length=args.max_length, padding=True,
                   return_tensors="pt")

    order = np.arange(len(train_texts))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(order) / args.batch_size))
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * steps), steps)
    model.train()
    for _ in range(args.epochs):
        np.random.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            batch = encode([train_texts[i] for i in idx]).to(device)
            labels = torch.tensor(train_y[idx], dtype=torch.long, device=device)
            loss = model(**batch, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()

    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(test_texts), args.batch_size * 2):
            batch = encode(test_texts[start:start + args.batch_size * 2]).to(device)
            probs = torch.softmax(model(**batch).logits.float(), dim=-1)[:, 1]
            scores.extend(probs.cpu().numpy().tolist())
    # Free GPU memory before the next fold (MPS otherwise runs out on long answers).
    del model, optim, sched
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return np.array(scores)


def cv_scores(rows, args, device) -> np.ndarray:
    texts = [r["response"] for r in rows]
    y = np.array([int(r["condition"] == pa.POSITIVE) for r in rows])
    groups = np.array([r["prompt_id"] for r in rows])
    scores = np.zeros(len(rows))
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=args.folds).split(texts, y, groups)):
        set_seed(args.seed + fold)
        t0 = time.time()
        scores[te] = fine_tune_and_score([texts[i] for i in tr], y[tr], [texts[i] for i in te],
                                         args, device)
        print(f"    fold {fold + 1}/{args.folds}: {time.time() - t0:.0f}s", flush=True)
    return scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--negative", default="he_prompt")
    parser.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    parser.add_argument("--model", default="dicta-il/dictabert")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=pa.SEED)
    parser.add_argument("--no-joint", action="store_true", help="skip the pooled model")
    args = parser.parse_args()

    pa.set_negative(args.negative)
    device = pick_device()
    print(f"device: {device}, model: {args.model}")
    runs = {g: pa.ok_rows(rows) for g, rows in pa.load_run(args.run_dir).items()}
    if not args.no_joint and len(runs) > 1:
        runs["joint"] = [r for g, rows in list(runs.items()) for r in rows]

    report = {"run_dir": " + ".join(str(d) for d in args.run_dir), "positive_label": pa.POSITIVE,
              "negative_label": pa.NEGATIVE, "model": args.model, "device": str(device),
              "settings": {k: getattr(args, k) for k in
                           ("epochs", "lr", "batch_size", "max_length", "folds", "seed")},
              "results": {}}
    pred_dir = Path("results/predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)
    for gen, rows in runs.items():
        print(f"[{gen}] {len(rows)} answers", flush=True)
        scores = cv_scores(rows, args, device)
        res = pa.auc_with_ci(rows, scores)
        res["by_task_type"] = {}
        for task in sorted({r["task_type"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["task_type"] == task]
            res["by_task_type"][task] = pa.auc_with_ci([rows[i] for i in idx], scores[idx])
        report["results"][gen] = res
        print(f"[{gen}] AUC {pa.fmt(res)}", flush=True)
        with (pred_dir / f"{args.out.name}_{gen}_oof.jsonl").open("w", encoding="utf-8") as f:
            for r, s in zip(rows, scores):
                f.write(json.dumps({"sample_id": r["sample_id"], "generator": r["generator"],
                                    "prompt_id": r["prompt_id"], "condition": r["condition"],
                                    "score_en_suffix": round(float(s), 6)}) + "\n")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    md = [f"# Fine-tuned BERT judge, grouped CV ({report['run_dir']})", "",
          f"Model `{args.model}`, label 1 = `{pa.POSITIVE}`, label 0 = `{pa.NEGATIVE}`, "
          f"{args.folds} folds by prompt id, settings {report['settings']}, device {device}.", "",
          "| generator | AUC [95% CI] | paired accuracy |", "|---|---|---|"]
    for gen, r in report["results"].items():
        md.append(f"| {gen} | {r['auc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] | {r['paired_accuracy']:.3f} |")
    md += ["", "## By task type", "", "| generator | task type | AUC [95% CI] | paired accuracy |",
           "|---|---|---|---|"]
    for gen, r in report["results"].items():
        for t, x in r["by_task_type"].items():
            md.append(f"| {gen} | {t} | {x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}] | {x['paired_accuracy']:.3f} |")
    args.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
