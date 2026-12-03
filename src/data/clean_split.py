"""c3: clean the c2 answers and split them into train/test (D-036, D-037, D-038).

Rules:
- Keep only `status == "ok"` records (the raw files also keep every failed attempt).
- Keep a prompt only if it has all four answers (2 conditions x 2 generators) and none of
  them is flagged `no_hebrew`; otherwise drop the whole prompt (D-036, D-037).
- Answers over 280 characters are kept (D-037).
- Split by prompt id, stratified by task type: 20% test, the rest train with a fold 0-4
  for grouped cross-validation (D-038). All four answers of a prompt share split and fold.

Usage:
    python -m src.data.clean_split
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

GENERATORS = ("gpt-5-mini", "nemotron")
CONDITIONS = ("he_prompt", "en_suffix")
KEEP_FIELDS = ("sample_id", "prompt_id", "source", "task_type", "condition", "label",
               "generator", "returned_model", "settings_hash", "prompt_text", "response",
               "finish_reason", "checks")


def load_ok(run_dir: Path) -> list[dict]:
    rows = []
    for g in GENERATORS:
        with (run_dir / f"{g}.jsonl").open(encoding="utf-8") as f:
            rows += [r for r in map(json.loads, f) if r["status"] == "ok"]
    return rows


def clean(rows: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Return kept rows and {dropped prompt_id: reason}."""
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_prompt[r["prompt_id"]].append(r)
    need = {(g, c) for g in GENERATORS for c in CONDITIONS}
    kept, dropped = [], {}
    for pid, rs in by_prompt.items():
        have = Counter((r["generator"], r["condition"]) for r in rs)
        if set(have) != need or max(have.values()) > 1:
            dropped[pid] = "missing_answer"
        elif any(r["checks"]["no_hebrew"] for r in rs):
            dropped[pid] = "no_hebrew"
        else:
            kept += rs
    return kept, dropped


def assign_splits(prompt_tasks: dict[str, str], test_share: float, folds: int,
                  seed: int) -> dict[str, tuple[str, int | None]]:
    """{prompt_id: (split, fold)}; per task type: shuffle, first test_share to test, rest round-robin folds."""
    rng = random.Random(seed)
    out: dict[str, tuple[str, int | None]] = {}
    for task in sorted(set(prompt_tasks.values())):
        ids = sorted(p for p, t in prompt_tasks.items() if t == task)
        rng.shuffle(ids)
        n_test = round(len(ids) * test_share)
        for i, pid in enumerate(ids):
            out[pid] = ("test", None) if i < n_test else ("train", (i - n_test) % folds)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=Path("data/raw/generations/c2_main"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/c3"))
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    kept, dropped = clean(load_ok(args.run_dir))
    splits = assign_splits({r["prompt_id"]: r["task_type"] for r in kept},
                           args.test_share, args.folds, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = {s: (args.out_dir / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "test")}
    counts: Counter = Counter()
    for r in sorted(kept, key=lambda r: r["sample_id"]):
        split, fold = splits[r["prompt_id"]]
        row = {k: r.get(k) for k in KEEP_FIELDS} | {"split": split, "fold": fold}
        files[split].write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[(split, r["generator"], r["task_type"])] += 1
    for f in files.values():
        f.close()

    prompts = Counter(s for s, _ in splits.values())
    summary = {
        "settings": {k: str(v) for k, v in vars(args).items()},
        "dropped_prompts": dict(sorted(dropped.items())),
        "prompts": dict(prompts),
        "answers": {"|".join(k): v for k, v in sorted(counts.items())},
        "train_folds_prompts": dict(sorted(Counter(f for s, f in splits.values() if s == "train").items())),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"dropped": Counter(dropped.values()), "prompts": prompts,
                      "answers": sum(counts.values())}, default=dict))


if __name__ == "__main__":
    main()
