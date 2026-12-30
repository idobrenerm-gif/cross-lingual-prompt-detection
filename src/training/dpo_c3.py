"""f2: DPO-like training of Qwen2.5-0.5B with LoRA on the c3 answer pairs.

The lecturer's second suggestion of 2026-12-16 (`docs/LECTURER_SPEC.md`). For each prompt the
E answer (en_suffix) is "chosen" and the H answer (he_prompt) is "rejected": not better, only
the class whose probability should rise. The pairs have no prompt, so every answer gets the
same fixed prefix (`<|endoftext|>`); without one, trl would take the words that the two answers
share at the start as the prompt.

Score of one answer = log p(answer) in the trained model minus the original model (summed over
tokens, end token included), which is the quantity DPO trains. Higher = more likely E.

By default nothing touches the test set: train on folds 1-4 of train, score fold 0. Choose
settings that way (D-041), then run once with `--final` (all of train, scored on test).

    python -m src.training.dpo_c3 --generator nemotron --limit 50            # small trial
    python -m src.training.dpo_c3 --generator nemotron --out results/metrics/f2_dpo_nemotron

f4 and f5 use `--score-both` (the held-out answers of both generators are scored, whichever
generator the model was trained on) and `--save-adapter` (the f2 models were not kept).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.evaluation import pilot_analysis as pa
from src.evaluation.baselines import load, split_by_generator
from src.evaluation.perplexity import MODEL, answer_losses

C3 = Path("data/processed/c3")
PREFIX = "<|endoftext|>"  # also Qwen's end-of-text token, which trl appends to every answer
HELD_OUT_FOLD = 0


def make_pairs(rows: list[dict]) -> list[dict]:
    """One {prompt, chosen, rejected} per source prompt and generator."""
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["generator"], r["prompt_id"]), {})[r["condition"]] = r["response"]
    return [{"prompt": PREFIX, "chosen": c[pa.POSITIVE], "rejected": c[pa.NEGATIVE]}
            for c in cells.values()]


def limit_prompts(rows: list[dict], n: int | None, seed: int) -> list[dict]:
    if n is None:
        return rows
    ids = sorted({r["prompt_id"] for r in rows})
    keep = set(np.random.default_rng(seed).permutation(ids)[:n])
    return [r for r in rows if r["prompt_id"] in keep]


def dpo_scores(rows: list[dict], model, tokenizer) -> np.ndarray:
    """log p(answer) in the trained model minus the original model (adapter switched off)."""
    texts = [PREFIX + r["response"] + PREFIX for r in rows]
    total = lambda: np.array([-loss * n for loss, n in answer_losses(texts, tokenizer, model)])
    model.eval()
    trained = total()
    with model.disable_adapter():
        return trained - total()


def train_model(pairs: list[dict], args):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    trainer = DPOTrainer(
        model=AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32),
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(pairs),
        args=DPOConfig(output_dir="/tmp/f2_dpo", learning_rate=args.lr, num_train_epochs=args.epochs,
                       per_device_train_batch_size=args.batch_size, seed=args.seed, bf16=False,
                       fp16=False, gradient_checkpointing=False, save_strategy="no",
                       report_to="none", logging_steps=10),
        peft_config=LoraConfig(r=16, target_modules="all-linear", task_type="CAUSAL_LM"))
    start = time.time()
    trainer.train()
    return trainer.model, tokenizer, time.time() - start, trainer.state.global_step


def summary(rows: list[dict], scores: np.ndarray) -> dict:
    out = pa.auc_with_ci(rows, scores)
    out["spearman_length"] = round(float(spearmanr(scores, [len(r["response"]) for r in rows]).statistic), 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", required=True, choices=["gpt-5-mini", "nemotron", "joint"])
    ap.add_argument("--limit", type=int, help="use only this many prompts for training and for scoring")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=pa.SEED)
    ap.add_argument("--final", action="store_true", help="train on all of train and score the test set")
    ap.add_argument("--score-both", action="store_true", help="score the held-out answers of both generators")
    ap.add_argument("--save-adapter", type=Path, help="folder for the trained LoRA adapter")
    ap.add_argument("--out", type=Path, help="output prefix (.json, and _scores.jsonl per answer)")
    args = ap.parse_args()

    score_on = "joint" if args.score_both else args.generator
    by_gen = split_by_generator(load(C3 / "train.jsonl"))
    train = by_gen[args.generator]
    if args.final:
        held = split_by_generator(load(C3 / "test.jsonl"))[score_on]
    else:
        held = [r for r in by_gen[score_on] if r["fold"] == HELD_OUT_FOLD]
        train = [r for r in train if r["fold"] != HELD_OUT_FOLD]
    train, held = (limit_prompts(x, args.limit, args.seed) for x in (train, held))

    model, tokenizer, seconds, steps = train_model(make_pairs(train), args)
    if args.save_adapter:
        model.save_pretrained(args.save_adapter)
    report = {"model": MODEL, "settings": {k: v for k, v in vars(args).items() if k not in ("out", "save_adapter")},
              "train_seconds": round(seconds), "steps": steps}
    start = time.time()
    scores = dpo_scores(held, model, tokenizer)
    report["score_seconds"] = round(time.time() - start)
    split = "test" if args.final else "held_out_fold"
    report[split] = summary(held, scores)
    if args.score_both:
        for g in sorted({r["generator"] for r in held}):
            idx = [i for i, r in enumerate(held) if r["generator"] == g]
            report[f"{split}_{g}"] = summary([held[i] for i in idx], scores[idx])
    seen = limit_prompts(train, 50, args.seed)  # did it learn anything at all?
    report["seen_in_training"] = summary(seen, dpo_scores(seen, model, tokenizer))
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_name(args.out.name + ".json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        with args.out.with_name(args.out.name + "_scores.jsonl").open("w", encoding="utf-8") as f:
            for r, s in zip(held, scores):
                f.write(json.dumps({k: r[k] for k in ("sample_id", "generator", "prompt_id", "task_type",
                                                     "condition")} | {"score_en_suffix": round(float(s), 6)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
