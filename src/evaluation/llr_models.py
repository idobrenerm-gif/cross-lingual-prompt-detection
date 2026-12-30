"""f16: does a stronger language model improve the likelihood ratio of f12?

**Train only**, like `prompt_aware.py`: neither the c3 test file nor the f14 answers are opened.
The feature sets, folds, classifier and checks are those of f12; only the model behind
log p(answer | English prompt) - log p(answer | Hebrew prompt) changes. No model is trained.

Rules, fixed on 2026-12-30 before any of these models was run:
- Three models, all base models: Qwen2.5-7B (same family as now, 14 times larger), DictaLM 2.0
  (7B, adapted to Hebrew) and DictaLM 3.0 1.7B (small, adapted to Hebrew). No others are added after
  the results are seen.
- Candidates: f12 as it is, f12 with the ratio of each model in place of the current one, and
  f12_all with the ratios of all four models. `llr_*` sets (the ratio alone) are only descriptive.
- The candidate with the highest out-of-fold AUC, averaged over the two generators, goes on to f17
  and f18. If that is f12_all, f17 uses the best single model. All candidates are reported.
- Each candidate is compared with f12 (bootstrap over prompts, Holm over candidates and generators).

The 7B models run in 8 bits, which fits a 16 GB GPU; the 1.7B model runs in 16 bits.

    python -m src.evaluation.llr_models --score qwen7b        # GPU, once per model
    python -m src.evaluation.llr_models --out results/metrics/f16_llr_models
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation import detectability as d
from src.evaluation import pilot_analysis as pa
from src.evaluation import prompt_aware as f12
from src.evaluation.baselines import load

# key: (model, revision, load in 8 bits)
MODELS = {
    "qwen7b": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796", True),
    "dictalm2": ("dicta-il/dictalm2.0", "f8ab3208e95a7b44a9a2fbb9bbbdd8ea11be509d", True),
    "dictalm3_1b7": ("dicta-il/DictaLM-3.0-1.7B-Base", "b0bdc0d1b236f60ea99a2b844745d2b3d199ad66", False),
}
SETS = ({"f12": ("surface", "echo", "llr")}
        | {f"f12_{m}": ("surface", "echo", m) for m in MODELS}
        | {"f12_all": ("surface", "echo", "llr", *MODELS)}
        | {"llr": ("llr",)} | {f"llr_{m}": (m,) for m in MODELS})
CANDIDATES = [s for s in SETS if s.startswith("f12")]


def llr_path(key: str) -> Path:
    return d.PRED / f"f16_llr_{key}_train.jsonl"


def loader(key: str):
    def load_model():
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        name, revision, eight_bit = MODELS[key]
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=torch.float16, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(load_in_8bit=True) if eight_bit else None)
        return AutoTokenizer.from_pretrained(name, revision=revision), model.eval()
    return load_model


def choose(report: dict) -> str:
    """Highest AUC averaged over the generators; f12 comes first, so it wins a tie."""
    return max(CANDIDATES, key=lambda s: np.mean([r[s]["auc"] for r in report.values()]))


def to_markdown(report: dict, chosen: str) -> str:
    cell = lambda x: f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
    md = ["# Stronger language models for the likelihood ratio (f16): train only", "",
          "Out-of-fold scores on the c3 train part; **the test set was not used**. Rules and definitions: docstring "
          "of `src/evaluation/llr_models.py`, fixed before the run. AUC with 95% bootstrap intervals over prompts; "
          "`Holm` = p corrected for all candidates and both generators.", "",
          "Models: " + "; ".join(f"`{k}` = `{m}`{' in 8 bits' if q else ''}" for k, (m, _, q) in MODELS.items())
          + "; `llr` = `Qwen/Qwen2.5-0.5B`, as in f12.", "",
          f"Chosen by the rule: **{chosen}**. The chosen AUC is slightly optimistic, because it is the best of "
          f"{len(CANDIDATES)} candidates on the same data.", "",
          "| generator | features | AUC | minus f12 [95% CI] | Holm p | length-matched AUC | "
          "labels swapped: mean (range) |",
          "|---|---|---|---|---|---|---|"]
    for g, sets in report.items():
        for name, r in sets.items():
            v, s = r.get("vs_f12"), r["shuffled"]
            diff = f"{v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p_holm']:.3f}" \
                if v and "p_holm" in v else "- | -"
            md.append(f"| {g} | {name} | {cell(r)} | {diff} | {cell(r['matched'])} | "
                      f"{s['mean']:.3f} ({s['min']:.3f} to {s['max']:.3f}) |")
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--score", choices=MODELS, help="score the train answers with one model (needs a GPU)")
    what.add_argument("--out", type=Path, help="output prefix (.json, .md) of the comparison")
    args = ap.parse_args()
    rows = load(f12.TRAIN)
    if args.score:
        f12.cached_llr(rows, llr_path(args.score), loader(args.score))
        return 0
    missing = [str(llr_path(m)) for m in MODELS if not llr_path(m).exists()]
    if missing:
        ap.error("run --score first, missing: " + ", ".join(missing))
    prompt_he = {p["prompt_id"]: p["prompt_he"] for p in load(f12.PROMPTS)}
    blocks = {"surface": np.array([pa.artifact_features(r["response"]) for r in rows]),
              "echo": np.array([f12.echo_features(r["response"], prompt_he[r["prompt_id"]]) for r in rows]),
              "llr": f12.cached_llr(rows, d.PRED / "f12_llr_train.jsonl"),
              **{m: f12.cached_llr(rows, llr_path(m)) for m in MODELS}}
    report = {}
    for g in d.GENS:
        at = [i for i, r in enumerate(rows) if r["generator"] == g]
        report[g], _ = f12.analyse([rows[i] for i in at], {k: v[at] for k, v in blocks.items()}, SETS, "f12")
    d.add_holm([r[s]["vs_f12"] for r in report.values() for s in CANDIDATES[1:]])
    chosen = choose(report)
    args.out.with_suffix(".json").write_text(json.dumps({"chosen": chosen, "generators": report}, indent=1),
                                             encoding="utf-8")
    md = to_markdown(report, chosen)
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
