"""d5 / e8: pick the most confident paired errors of a d4 DictaBERT model on test.

A paired error is a (generator, prompt) pair where the model gives the `he_prompt`
answer a higher `en_suffix` score than the `en_suffix` answer. Its confidence is
the score gap. We take the top N per generator x task type, so the sample covers
both generators and all three task types evenly.

    python -m src.evaluation.error_sample --out results/metrics/d5_error_sample
    python -m src.evaluation.error_sample --model per_generator --out results/metrics/e8_error_sample

`--model joint` (default, d5) reads the joint model's scores; `--model per_generator` (e8)
reads each generator's own model, the models of the main results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA = Path("data/processed/c3/test.jsonl")
PRED = {"joint": ["results/predictions/d4_dictabert_joint_test.jsonl"],
        "per_generator": ["results/predictions/d4_dictabert_gpt-5-mini_test.jsonl",
                          "results/predictions/d4_dictabert_nemotron_test.jsonl"]}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def paired_errors(preds: list[dict]) -> list[dict]:
    """One row per (generator, prompt) where s(he_prompt) > s(en_suffix), with gap."""
    pairs: dict[tuple, dict] = {}
    for p in preds:
        key = (p["generator"], p["prompt_id"])
        pairs.setdefault(key, {"generator": p["generator"], "prompt_id": p["prompt_id"],
                               "task_type": p["task_type"]})[p["condition"]] = p["score_en_suffix"]
    out = []
    for r in pairs.values():
        gap = r["he_prompt"] - r["en_suffix"]
        if gap > 0:
            out.append({**r, "gap": gap})
    return out


def pick(errors: list[dict], per_cell: int) -> list[dict]:
    cells: dict[tuple, list[dict]] = {}
    for e in errors:
        cells.setdefault((e["generator"], e["task_type"]), []).append(e)
    chosen = []
    for key in sorted(cells):
        chosen += sorted(cells[key], key=lambda e: (-e["gap"], e["prompt_id"]))[:per_cell]
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-cell", type=int, default=5)
    ap.add_argument("--model", choices=sorted(PRED), default="joint")
    a = ap.parse_args()

    rows = {(r["generator"], r["prompt_id"], r["condition"]): r for r in load(DATA)}
    errors = paired_errors([p for f in PRED[a.model] for p in load(Path(f))])
    chosen = pick(errors, a.per_cell)
    for i, e in enumerate(chosen, 1):
        e["id"] = f"E{i:02d}"
        for c in ("en_suffix", "he_prompt"):
            r = rows[(e["generator"], e["prompt_id"], c)]
            e[f"{c}_prompt"] = r["prompt_text"]
            e[f"{c}_response"] = r["response"]

    a.out.with_suffix(".json").write_text(
        json.dumps({"n_paired_errors": len(errors), "sample": chosen}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    lines = [f"# Error sample: {len(chosen)} most confident paired errors of the d4 {a.model} DictaBERT",
             "", f"All paired errors on test: {len(errors)}. E = `en_suffix`, H = `he_prompt`; "
             "scores are P(en_suffix).", ""]
    for e in chosen:
        lines += [f"## {e['id']} {e['generator']} / {e['task_type']} / `{e['prompt_id']}` "
                  f"(s_H {e['he_prompt']:.3f} > s_E {e['en_suffix']:.3f})", "",
                  f"- E prompt: {e['en_suffix_prompt']}", f"- E answer: {e['en_suffix_response']}",
                  f"- H prompt: {e['he_prompt_prompt']}", f"- H answer: {e['he_prompt_response']}", ""]
    a.out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(errors)} paired errors, {len(chosen)} sampled -> {a.out}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
