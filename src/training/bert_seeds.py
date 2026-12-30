"""f1: DictaBERT as a comparison model, 3 seeds per generator with the d4 settings (D-048).

Two parts, both with fixed settings (nothing is chosen here):
  - `test`: trained on all of train, scored on test, as in d4 (reporting only, D-041);
  - `fold0`: trained on folds 1-4 of train, scored on fold 0, the prompts on which the f2
    settings are compared before the test set is used.
Each run is saved when it ends and skipped if its file exists, so an interrupted job can go on.

    python -m src.training.bert_seeds --out results/metrics/f1_dictabert
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.evaluation import pilot_analysis as pa
from src.evaluation.baselines import labels, load, split_by_generator
from src.training import bert_cv

C3 = Path("data/processed/c3")
PRED = Path("results/predictions")
GENS = ("nemotron", "gpt-5-mini")
SEEDS = tuple(pa.SEED + i for i in range(3))  # the first is the d4 seed
SETTINGS = {"model": "dicta-il/dictabert", "epochs": 3, "lr": 2e-5, "batch_size": 16, "max_length": 128}


def split(part: str, train: list[dict], test: list[dict]) -> tuple[list[dict], list[dict]]:
    if part == "test":
        return train, test
    return [r for r in train if r["fold"] != 0], [r for r in train if r["fold"] == 0]


def run(fit: list[dict], held: list[dict], seed: int, path: Path, device) -> None:
    bert_cv.set_seed(seed)
    scores = bert_cv.fine_tune_and_score([r["response"] for r in fit], labels(fit),
                                         [r["response"] for r in held], SimpleNamespace(**SETTINGS), device)
    lines = [json.dumps({k: r[k] for k in ("sample_id", "generator", "prompt_id", "task_type", "condition")}
                        | {"score_en_suffix": round(float(s), 6)}) for r, s in zip(held, scores)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarise(held: list[dict], paths: list[Path]) -> dict:
    runs = []
    for path in paths:
        by_id = {p["sample_id"]: p["score_en_suffix"] for p in load(path)}
        runs.append(pa.auc_with_ci(held, np.array([by_id[r["sample_id"]] for r in held])))
    auc, acc = ([r[k] for r in runs] for k in ("auc", "paired_accuracy"))
    return {"runs": runs, "auc_mean": round(float(np.mean(auc)), 3), "auc_sd": round(float(np.std(auc, ddof=1)), 3),
            "paired_accuracy_mean": round(float(np.mean(acc)), 3)}


def to_markdown(report: dict) -> str:
    md = ["# DictaBERT, 3 seeds (f1)", "",
          f"Settings {report['settings']}, seeds {report['seeds']}. `test`: trained on all of train. `fold0`: "
          "trained on folds 1-4 of train, scored on fold 0. SD is over seeds; the interval of each run is a "
          "bootstrap over prompts.", "",
          "| scored on | generator | AUC mean | SD | AUC per seed [95% CI] | paired accuracy, mean |",
          "|---|---|---|---|---|---|"]
    for part, gens in report["results"].items():
        for gen, r in gens.items():
            runs = "; ".join(f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]" for x in r["runs"])
            md.append(f"| {part} | {gen} | {r['auc_mean']:.3f} | {r['auc_sd']:.3f} | {runs} | "
                      f"{r['paired_accuracy_mean']:.3f} |")
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="output prefix (.json, .md)")
    out = ap.parse_args().out
    device = bert_cv.pick_device()
    train, test = (split_by_generator(load(C3 / f"{s}.jsonl")) for s in ("train", "test"))
    report = {"settings": SETTINGS, "seeds": list(SEEDS), "results": {}}
    for part in ("fold0", "test"):
        report["results"][part] = {}
        for gen in GENS:
            fit, held = split(part, train[gen], test[gen])
            paths = [PRED / f"{out.name}_{gen}_{part}_seed{s}.jsonl" for s in SEEDS]
            for seed, path in zip(SEEDS, paths):
                start = time.time()
                if not path.exists():
                    run(fit, held, seed, path, device)
                print(f"{part} {gen} seed {seed}: {time.time() - start:.0f}s", flush=True)
            report["results"][part][gen] = summarise(held, paths)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
