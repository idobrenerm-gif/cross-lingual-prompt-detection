"""f9: the DPO models of f2 with 3 seeds, test answers of both generators. Reporting only (D-041).

The first seed is the reported f2 run; the other two come from `notebooks/09_dpo_seeds_f9_kaggle.ipynb`.
AUC is computed again from the saved scores and must match the file of each run.

    python -m src.evaluation.dpo_seeds --out results/metrics/f9_dpo_seeds
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.baselines import load, split_by_generator
from src.training.bert_seeds import C3, SEEDS, summarise

RUNS = Path("results/experiment_logs/f2_dpo")
MODELS = ("gpt-5-mini", "nemotron", "joint")
SAME = ("lr", "epochs", "batch_size", "limit", "final", "score_both", "generator")


def run_files(model: str) -> list[Path]:
    """The .json of each seed, checked: same settings, the right seed."""
    paths = [RUNS / f"{model}_final_both{f'_seed{s}' if i else ''}.json" for i, s in enumerate(SEEDS)]
    settings = [json.loads(p.read_text())["settings"] for p in paths]
    if [s["seed"] for s in settings] != list(SEEDS) or any(s[k] != settings[0][k] for s in settings for k in SAME):
        raise ValueError(f"{model}: the runs differ in more than the seed")
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    out = ap.parse_args().out
    test = split_by_generator(load(C3 / "test.jsonl"))
    report = {"seeds": list(SEEDS), "results": {}}
    md = ["# DPO-like training, 3 seeds (f9)", "",
          "Qwen2.5-0.5B, settings of f2, test answers; reporting only, nothing is chosen here (D-041). Seeds "
          f"{', '.join(map(str, SEEDS))}; the first is the f2 run. SD is over seeds; the interval of each run is a "
          "bootstrap over prompts.", "",
          "| trained on | scored on | AUC mean | SD | AUC per seed [95% CI] | paired accuracy, mean |",
          "|---|---|---|---|---|---|"]
    for model in MODELS:
        paths = run_files(model)
        report["results"][model] = {}
        for gen in ("gpt-5-mini", "nemotron"):
            r = summarise(test[gen], [p.with_name(p.stem + "_scores.jsonl") for p in paths])
            saved = [json.loads(p.read_text())[f"test_{gen}"]["auc"] for p in paths]
            if any(abs(x["auc"] - y) > 0.0015 for x, y in zip(r["runs"], saved)):
                raise ValueError(f"{model} on {gen}: the scores do not give the saved AUC {saved}")
            report["results"][model][gen] = r
            runs = "; ".join(f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]" for x in r["runs"])
            md.append(f"| {model} | {gen} | {r['auc_mean']:.3f} | {r['auc_sd']:.3f} | {runs} | "
                      f"{r['paired_accuracy_mean']:.3f} |")
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
