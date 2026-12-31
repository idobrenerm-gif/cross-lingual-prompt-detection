"""Sample the 200 pilot prompts to translate into Hebrew (task b3).

Usage (from the repo root):
    python -m src.data.translation_sample            # b3 pilot sample
    python -m src.data.translation_sample --stage c1 # final list (D-035)
    python -m src.data.translation_sample --stage f14 # confirmation set
    python -m src.data.translation_sample --stage f19 # translation control (train prompts)

Reads the b1 candidate pool, drops flagged and time-sensitive prompts, and
draws a fixed-seed sample per task type (see configs/translation.yaml).
Review groups are assigned here, before any translation exists, so the
hand-checked prompts cannot be picked by how their translations look.

Writes (with another --stage: <stage>_prompts_en.jsonl and <stage>_sample_counts.json):
- data/processed/b3_prompts_en.jsonl        the sampled English prompts
- results/metrics/b3_sample_counts.json     pool and sample counts
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "translation.yaml"
CANDIDATES_PATH = REPO_ROOT / "data" / "processed" / "prompt_candidates.jsonl"
SAMPLE_PATH = REPO_ROOT / "data" / "processed" / "b3_prompts_en.jsonl"
COUNTS_PATH = REPO_ROOT / "results" / "metrics" / "b3_sample_counts.json"

# Simple on purpose: it catches explicit time words only, not facts that
# happen to change over time.
TIME_SENSITIVE = re.compile(
    r"\b(current(ly)?|today|right now|latest|this year|recent(ly)?|nowadays)\b",
    re.IGNORECASE,
)

KEPT_FIELDS = ("source", "source_id", "split", "category", "task_type")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write through a temp file, so an interrupted run keeps the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def is_eligible(candidate: dict) -> bool:
    return not candidate["flag_any"] and not TIME_SENSITIVE.search(candidate["prompt"])


def prompt_id(candidate: dict) -> str:
    return f"{candidate['source']}-{candidate['source_id']}"


def sample_prompts(
    candidates: list[dict], settings: dict, exclude: frozenset[str] = frozenset()
) -> list[dict]:
    """Draw the sample. The result does not depend on the candidates' order.

    Prompts whose id is in `exclude` (e.g. the pilot sample) are never drawn.
    """
    sample = []
    for task_type, size in settings["per_task_type"].items():
        pool = sorted(
            (
                c for c in candidates
                if c["task_type"] == task_type and is_eligible(c)
                and prompt_id(c) not in exclude
            ),
            key=lambda c: (c["source"], c["source_id"]),
        )
        if len(pool) < size:
            raise ValueError(f"{task_type}: need {size} prompts, only {len(pool)} eligible")
        # One generator per task type: changing one size leaves the others as is.
        rng = random.Random(f"{settings['seed']}-{task_type}")
        drawn = rng.sample(pool, size)

        # The draw order is random, so consecutive slices are random groups.
        groups = [
            name
            for name, sizes in settings["review_groups"].items()
            for _ in range(sizes[task_type])
        ]
        if len(groups) > size:
            raise ValueError(f"{task_type}: review groups need more than {size} prompts")
        groups += [None] * (size - len(groups))

        for candidate, group in zip(drawn, groups):
            record = {"prompt_id": prompt_id(candidate)}
            record.update({field: candidate[field] for field in KEPT_FIELDS})
            record["source_prompt_en"] = candidate["prompt"]
            record["review_group"] = group
            sample.append(record)
    return sample


def count_summary(candidates: list[dict], sample: list[dict], settings: dict) -> dict:
    unflagged = [c for c in candidates if not c["flag_any"]]
    eligible = [c for c in candidates if is_eligible(c)]
    return {
        "seed": settings["seed"],
        "candidates": len(candidates),
        "unflagged": len(unflagged),
        "time_sensitive_dropped": len(unflagged) - len(eligible),
        "eligible_per_task_type": dict(sorted(Counter(c["task_type"] for c in eligible).items())),
        "sampled": len(sample),
        "sampled_per_task_type_and_source": dict(
            sorted(Counter(f"{r['task_type']}/{r['source']}" for r in sample).items())
        ),
        "review_groups": dict(
            sorted(Counter(r["review_group"] or "none" for r in sample).items())
        ),
    }


def load_candidates(settings: dict) -> list[dict]:
    candidates = read_jsonl(CANDIDATES_PATH)
    if "only" not in settings:
        return candidates
    ids = {r["prompt_id"] for r in read_jsonl(REPO_ROOT / settings["only"])}
    return [c for c in candidates if prompt_id(c) in ids]


def load_exclude(settings: dict) -> frozenset[str]:
    files = settings.get("exclude") or []
    files = [files] if isinstance(files, str) else files
    ids = {r["prompt_id"] for f in files for r in read_jsonl(REPO_ROOT / f)}
    return frozenset(ids | set(settings.get("exclude_ids") or []))


def stage_paths(stage: str) -> tuple[Path, Path]:
    if stage == "b3":
        return SAMPLE_PATH, COUNTS_PATH
    return SAMPLE_PATH.with_name(f"{stage}_prompts_en.jsonl"), COUNTS_PATH.with_name(
        f"{stage}_sample_counts.json"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sample prompts to translate.")
    parser.add_argument("--stage", default="b3", choices=["b3", "c1", "f14", "f19"])
    args = parser.parse_args(argv)

    settings = load_config()["sample" if args.stage == "b3" else f"{args.stage}_sample"]
    candidates = load_candidates(settings)
    exclude = load_exclude(settings)
    sample = sample_prompts(candidates, settings, exclude)
    sample_path, counts_path = stage_paths(args.stage)
    write_jsonl(sample, sample_path)

    summary = count_summary(candidates, sample, settings)
    if exclude:
        summary["excluded_prompt_ids"] = len(exclude)
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2)
    counts_path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
