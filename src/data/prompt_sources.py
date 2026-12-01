"""Select candidate source prompts from no_robots and databricks-dolly-15k (task b1).

Usage (from the repo root):
    python -m src.data.prompt_sources

What it does:
1. Downloads both datasets from the Hugging Face Hub and records the exact
   dataset revision (commit sha) that was used.
2. Maps every row to one schema: source, source_id, category, prompt,
   reference_response.
3. Keeps only task types with a short answer that needs no reasoning and no
   attached passage (see KEPT_CATEGORIES), single-turn prompts only.
4. Keeps only short prompts and prompts whose human reference answer is short
   (MAX_PROMPT_CHARS, MAX_REFERENCE_CHARS). The reference answer is used as a
   proxy for "this prompt leads to a short answer".
5. Writes:
   - data/processed/prompt_candidates.jsonl      the kept prompts, with
                                                   review flags (see FLAG_PATTERNS)
   - results/metrics/prompt_sources_counts.csv   counts per source and category
   - results/metrics/prompt_sources_counts.md    the same table, readable
   - results/metrics/prompt_sources_meta.json    revisions, thresholds, totals
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CANDIDATES_PATH = REPO_ROOT / "data" / "processed" / "prompt_candidates.jsonl"
METRICS_DIR = REPO_ROOT / "results" / "metrics"

NO_ROBOTS = "HuggingFaceH4/no_robots"
DOLLY = "databricks/databricks-dolly-15k"

# Task types kept for the study. Everything else is dropped because it needs
# an attached passage (closed QA, summarization, extraction, rewrite), is
# multi-turn (chat), has near one-word answers (classification) or needs
# reasoning / long output (coding).
KEPT_CATEGORIES = {
    "no_robots": {"Generation", "Open QA", "Brainstorm"},
    "dolly": {"open_qa", "general_qa", "brainstorming", "creative_writing"},
}

# Unified task-type labels, so both sources can be counted together.
TASK_TYPE = {
    "Open QA": "open_qa",
    "open_qa": "open_qa",
    "general_qa": "open_qa",
    "Brainstorm": "brainstorm",
    "brainstorming": "brainstorm",
    "Generation": "short_writing",
    "creative_writing": "short_writing",
}

# Review flags. Flagged prompts are kept in the candidates file but marked,
# because translating them into Hebrew changes the task itself (English-only
# form constraints), they carry a passage that must be translated too, or
# they ask for reasoning / calculation. Whether to drop them is decided when
# the final prompt list is built (task c1). Regexes are deliberately simple;
# they over-flag a little rather than miss cases.
FLAG_PATTERNS = {
    "flag_language_specific": re.compile(
        r"\b(rhym\w*|acrostic|alliterat\w*|haikus?|limericks?|tankas?|sonnets?|"
        r"syllabl\w*|puns?|anagrams?|palindromes?|wordplay|word play|all caps|"
        r"spell(ed|ing)?|(starts?|begins?|beginning|starting) with the letter)\b"
        r"|\b\d-\d-\d\b",
        re.IGNORECASE,
    ),
    "flag_embedded_text": re.compile(
        r"\b(the following|this text|passage|below:|"
        r"this (paragraph|article|email|message|blog post|sentence|poem|story))\b"
        r"|\n",
        re.IGNORECASE,
    ),
    "flag_reasoning": re.compile(
        r"\b(solve|calculate|compute|equation|riddle|prove|step[- ]by[- ]step)\b"
        r"|\d\s*[+*/×=]\s*\d",
        re.IGNORECASE,
    ),
}

MAX_PROMPT_CHARS = 300
MAX_REFERENCE_CHARS = 500
REFERENCE_LENGTH_BANDS = (280, 500, 1000)


@dataclass
class PromptRow:
    source: str
    source_id: str
    split: str
    category: str
    prompt: str
    reference_response: str
    has_context: bool
    single_turn: bool

    @property
    def task_type(self) -> str:
        return TASK_TYPE.get(self.category, "dropped")


def rows_from_no_robots(records, split: str) -> list[PromptRow]:
    rows = []
    for rec in records:
        messages = rec["messages"]
        roles = [m["role"] for m in messages]
        # Single turn = optional system message is NOT allowed (it is extra
        # context we cannot translate fairly), then exactly user, assistant.
        single_turn = roles == ["user", "assistant"]
        answer = messages[-1]["content"] if roles and roles[-1] == "assistant" else ""
        rows.append(
            PromptRow(
                source="no_robots",
                source_id=rec["prompt_id"],
                split=split,
                category=rec["category"],
                prompt=rec["prompt"].strip(),
                reference_response=answer.strip(),
                has_context="system" in roles,
                single_turn=single_turn,
            )
        )
    return rows


def rows_from_dolly(records) -> list[PromptRow]:
    rows = []
    for i, rec in enumerate(records):
        rows.append(
            PromptRow(
                source="dolly",
                source_id=str(i),
                split="train",
                category=rec["category"],
                prompt=rec["instruction"].strip(),
                reference_response=rec["response"].strip(),
                has_context=bool(rec["context"].strip()),
                single_turn=True,
            )
        )
    return rows


def drop_reason(row: PromptRow) -> str | None:
    """Return why a row is dropped, or None if it is kept."""
    if row.category not in KEPT_CATEGORIES[row.source]:
        return "category"
    if not row.single_turn:
        return "multi_turn"
    if row.has_context:
        return "has_context"
    if not row.prompt or not row.reference_response:
        return "empty"
    if len(row.prompt) > MAX_PROMPT_CHARS:
        return "long_prompt"
    if len(row.reference_response) > MAX_REFERENCE_CHARS:
        return "long_reference"
    return None


def dedupe(rows: list[PromptRow]) -> list[PromptRow]:
    """Drop exact duplicate prompts (case and whitespace insensitive)."""
    seen, out = set(), []
    for row in rows:
        key = " ".join(row.prompt.lower().split())
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def count_table(all_rows: list[PromptRow], kept: list[PromptRow]) -> list[dict]:
    """One line per (source, category): totals before and after filtering."""
    table = []
    keys = sorted({(r.source, r.category) for r in all_rows})
    for source, category in keys:
        group = [r for r in all_rows if r.source == source and r.category == category]
        kept_group = [r for r in kept if r.source == source and r.category == category]
        in_scope = category in KEPT_CATEGORIES[source]
        ref_lengths = [len(r.reference_response) for r in group]
        line = {
            "source": source,
            "category": category,
            "task_type": TASK_TYPE.get(category, "dropped") if in_scope else "dropped",
            "total": len(group),
            "kept": len(kept_group),
            "median_reference_chars": int(statistics.median(ref_lengths)) if ref_lengths else 0,
        }
        if in_scope:
            eligible = [
                r for r in group
                if drop_reason(r) in (None, "long_reference")
            ]
            for band in REFERENCE_LENGTH_BANDS:
                line[f"ref_le_{band}"] = sum(
                    len(r.reference_response) <= band for r in eligible
                )
        table.append(line)
    return table


def review_flags(prompt: str) -> dict[str, bool]:
    return {name: bool(rx.search(prompt)) for name, rx in FLAG_PATTERNS.items()}


def to_record(row: PromptRow) -> dict:
    record = asdict(row)
    record["task_type"] = row.task_type
    record["prompt_chars"] = len(row.prompt)
    record["reference_chars"] = len(row.reference_response)
    record.update(review_flags(row.prompt))
    record["flag_any"] = any(record[name] for name in FLAG_PATTERNS)
    return record


def flag_summary(records: list[dict]) -> dict[str, dict[str, int]]:
    """Per task type: kept, count per flag, and unflagged ("clean")."""
    summary: dict[str, dict[str, int]] = {}
    for rec in records:
        line = summary.setdefault(
            rec["task_type"],
            {"kept": 0, **{name: 0 for name in FLAG_PATTERNS}, "clean": 0},
        )
        line["kept"] += 1
        for name in FLAG_PATTERNS:
            line[name] += rec[name]
        line["clean"] += not rec["flag_any"]
    return summary


def task_type_totals(kept: list[PromptRow]) -> dict[str, dict[str, int]]:
    totals: dict[str, dict[str, int]] = {}
    for row in kept:
        by_source = totals.setdefault(row.task_type, {"no_robots": 0, "dolly": 0})
        by_source[row.source] += 1
    return totals


def write_markdown(table, totals, flags, path: Path) -> None:
    lines = [
        "# Prompt sources: counts per category (task b1)",
        "",
        f"Filters: kept categories only, single turn, no attached context, "
        f"prompt <= {MAX_PROMPT_CHARS} chars, reference answer <= "
        f"{MAX_REFERENCE_CHARS} chars, exact duplicates removed.",
        "",
        "## Kept prompts per task type",
        "",
        "| Task type | no_robots | dolly | Total |",
        "|---|---|---|---|",
    ]
    for task, by_source in sorted(totals.items()):
        total = sum(by_source.values())
        lines.append(f"| {task} | {by_source['no_robots']} | {by_source['dolly']} | {total} |")
    grand = sum(sum(v.values()) for v in totals.values())
    lines.append(f"| **Total** | | | **{grand}** |")
    lines += [
        "",
        "## Review flags per task type",
        "",
        "Flagged prompts are kept but marked; dropping them is decided in task c1. "
        "`language_specific`: English-only form constraints (rhyme, haiku, acrostic, "
        "letters, puns). `embedded_text`: carries a text or list to translate too. "
        "`reasoning`: asks to solve or calculate. A prompt can have several flags.",
        "",
        "| Task type | Kept | language_specific | embedded_text | reasoning | Clean (no flag) |",
        "|---|---|---|---|---|---|",
    ]
    for task, f in sorted(flags.items()):
        lines.append(
            f"| {task} | {f['kept']} | {f['flag_language_specific']} | "
            f"{f['flag_embedded_text']} | {f['flag_reasoning']} | {f['clean']} |"
        )
    total_clean = sum(f["clean"] for f in flags.values())
    lines.append(f"| **Total** | **{grand}** | | | | **{total_clean}** |")
    lines += [
        "",
        "## All categories",
        "",
        "`ref<=N`: in-scope prompts (all filters except the reference-length one) "
        "whose reference answer has at most N characters.",
        "",
        "| Source | Category | Task type | Total | Kept | Median ref chars | ref<=280 | ref<=500 | ref<=1000 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for t in table:
        bands = [str(t.get(f"ref_le_{b}", "")) for b in REFERENCE_LENGTH_BANDS]
        lines.append(
            f"| {t['source']} | {t['category']} | {t['task_type']} | {t['total']} | "
            f"{t['kept']} | {t['median_reference_chars']} | " + " | ".join(bands) + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(table, path: Path) -> None:
    import csv

    fields = ["source", "category", "task_type", "total", "kept", "median_reference_chars"]
    fields += [f"ref_le_{b}" for b in REFERENCE_LENGTH_BANDS]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)


def load_sources() -> tuple[list[PromptRow], dict[str, str]]:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    revisions = {
        name: api.dataset_info(name).sha for name in (NO_ROBOTS, DOLLY)
    }
    rows: list[PromptRow] = []
    no_robots = load_dataset(NO_ROBOTS, revision=revisions[NO_ROBOTS])
    for split in no_robots:
        rows += rows_from_no_robots(no_robots[split], split)
    dolly = load_dataset(DOLLY, revision=revisions[DOLLY], split="train")
    rows += rows_from_dolly(dolly)
    return rows, revisions


def main() -> None:
    all_rows, revisions = load_sources()
    kept = dedupe([r for r in all_rows if drop_reason(r) is None])

    CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    records = [to_record(row) for row in kept]
    with CANDIDATES_PATH.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    table = count_table(all_rows, kept)
    totals = task_type_totals(kept)
    flags = flag_summary(records)
    write_csv(table, METRICS_DIR / "prompt_sources_counts.csv")
    write_markdown(table, totals, flags, METRICS_DIR / "prompt_sources_counts.md")

    drop_counts: dict[str, int] = {}
    for row in all_rows:
        reason = drop_reason(row) or "kept_before_dedupe"
        drop_counts[reason] = drop_counts.get(reason, 0) + 1
    meta = {
        "revisions": revisions,
        "kept_categories": {k: sorted(v) for k, v in KEPT_CATEGORIES.items()},
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "max_reference_chars": MAX_REFERENCE_CHARS,
        "rows_total": len(all_rows),
        "rows_kept": len(kept),
        "row_outcomes": drop_counts,
        "kept_per_task_type": totals,
        "review_flags_per_task_type": flags,
    }
    (METRICS_DIR / "prompt_sources_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print((METRICS_DIR / "prompt_sources_counts.md").read_text(encoding="utf-8"))
    print(json.dumps(meta["row_outcomes"], indent=2))


if __name__ == "__main__":
    main()
