"""f17: does it help to know how the likelihood ratio is spread over the answer?

f12 and f16 keep two numbers per answer: the total and the mean of
d_t = log p(token t | English prompt, earlier tokens) - log p(token t | Hebrew prompt, earlier tokens).
If a few tokens carry the signal, the mean hides them. Here d_t is saved for every token.

**Train only** for every choice, like `llr_models.py`; the same folds, classifier and checks.

Rules, fixed on 2026-12-31 before any token-level score existed:
- Language model: DictaLM 2.0, the best single model of f16.
- Five features (`token_features`), no others are added after the results are seen:
  sd         standard deviation of d
  top3       mean of the 3 largest d (the strongest evidence for the English prompt)
  bottom3    mean of the 3 smallest d (the strongest evidence for the Hebrew prompt)
  first5     mean of d over the first 5 tokens
  positive   share of tokens with d > 0
- One candidate, `f17` = f12_all + these features, against `f12_all`, the detector chosen in f16.
  The other sets only show where the signal comes from.
- `f17` replaces `f12_all` only if its out-of-fold AUC, averaged over the two generators, is higher and the
  gain is significant for at least one generator (bootstrap over prompts, Holm over the generators) and
  no generator loses significantly. Otherwise the simpler `f12_all` stays. Both are reported.

The c3 test part and f14 can be scored in the same GPU session (`--split test`, `--split f14`), so that the
frozen detector needs no further run. Those files stay unused until the detector is frozen (D-051, D-052);
the comparison below reads the train file only.

    python -m src.evaluation.token_llr --score dictalm2                 # GPU, train
    python -m src.evaluation.token_llr --out results/metrics/f17_token_llr
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.evaluation import detectability as d
from src.evaluation import llr_models as f16
from src.evaluation import pilot_analysis as pa
from src.evaluation import prompt_aware as f12
from src.evaluation.baselines import load

MODEL = "dictalm2"
QWEN_SMALL = "qwen05b"  # the model of f12; it completes f12_all and runs without a GPU
KEYS = (*f16.MODELS, QWEN_SMALL)
F14 = Path("data/raw/generations/f14_confirm")
SPLITS = ("train", "test", "f14")
F12_ALL = f16.SETS["f12_all"]
SETS = {"f12_all": F12_ALL, "f17": (*F12_ALL, "tokens"),
        f"f12_{MODEL}": ("surface", "echo", MODEL), f"f12_{MODEL}+tokens": ("surface", "echo", MODEL, "tokens"),
        "tokens": ("tokens",)}


def token_path(key: str, split: str) -> Path:
    return d.PRED / f"f17_tokens_{key}_{split}.jsonl"


def load_split(split: str) -> list[dict]:
    if split != "f14":
        return load(f12.TRAIN.with_name(f"{split}.jsonl"))
    rows = {}
    for g in d.GENS:
        for r in load(F14 / f"{g}.jsonl"):
            if r["status"] == "ok":
                rows[r["sample_id"]] = r  # the last ok record counts, as in generate.py
    return list(rows.values())


def token_logprobs(pairs: list[tuple[str, str]], tokenizer, model, batch_size: int = 4) -> list[list[float]]:
    """log p of every answer token, given the prompt and the earlier answer tokens."""
    import torch

    contexts = {p: tokenizer(p + "\n")["input_ids"] for p, _ in pairs}
    ids = [tokenizer(p + "\n" + a)["input_ids"] for p, a in pairs]
    for (p, a), x in zip(pairs, ids):
        if x[:len(contexts[p])] != contexts[p]:
            raise ValueError(f"the prompt is not a token prefix of prompt + answer: {a[:80]!r}")
        if len(x) == len(contexts[p]):
            raise ValueError("an answer has no tokens")
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out: list = [None] * len(ids)
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        width = max(len(ids[i]) for i in batch)
        x = torch.tensor([ids[i] + [0] * (width - len(ids[i])) for i in batch], device=model.device)
        mask = torch.tensor([[1] * len(ids[i]) + [0] * (width - len(ids[i])) for i in batch], device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=x, attention_mask=mask).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").cpu()
        for row, i in zip(loss, batch):
            # Position t of the loss belongs to token t + 1.
            values = (-row[len(contexts[pairs[i][0]]) - 1:len(ids[i]) - 1]).tolist()
            if not np.isfinite(values).all():
                raise ValueError("the model returned a non-finite loss (half-precision overflow?)")
            out[i] = values
        del logits, loss
        if model.device.type == "mps":
            torch.mps.empty_cache()
        if start // batch_size % 50 == 0:
            print(f"scored {start + len(batch)}/{len(order)} answers", file=sys.stderr, flush=True)
    return out


def score(rows: list[dict], path: Path, load_model) -> None:
    """Save the token log-probabilities of every answer under both versions of its prompt."""
    sent = {(r["prompt_id"], r["condition"]): r["prompt_text"] for r in rows}
    tokenizer, model = load_model()
    pairs = [(sent[(r["prompt_id"], c)], r["response"]) for c in (pa.POSITIVE, pa.NEGATIVE) for r in rows]
    values = token_logprobs(pairs, tokenizer, model)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r, en, he in zip(rows, values, values[len(rows):]):
            if len(en) != len(he):
                raise ValueError(f"{r['sample_id']}: the answer is split differently after the two prompts")
            f.write(json.dumps({"sample_id": r["sample_id"], "given_en": [round(v, 4) for v in en],
                                "given_he": [round(v, 4) for v in he]}) + "\n")
    tmp.replace(path)


def token_features(diff: np.ndarray) -> list[float]:
    ranked = np.sort(diff)
    return [float(v) for v in (diff.std(), ranked[-3:].mean(), ranked[:3].mean(), diff[:5].mean(), (diff > 0).mean())]


def load_diffs(rows: list[dict], path: Path) -> list[np.ndarray]:
    saved = {s["sample_id"]: s for s in load(path)}
    if set(saved) != {r["sample_id"] for r in rows}:
        raise ValueError(f"{path} does not match the answers; delete it and run again")
    return [np.array(saved[r["sample_id"]]["given_en"]) - np.array(saved[r["sample_id"]]["given_he"]) for r in rows]


def check_totals(rows: list[dict], tokens: list[dict], totals: list[dict]) -> dict:
    """The token values must add up to the f16 totals of the same model.

    f16 subtracts two separate 8-bit passes (prompt + answer, prompt alone) in other batches, so its totals differ by
    about 1 nat, which is large next to the ratio. Each log-probability must therefore agree closely (> 0.999), the
    ratio less so (> 0.95; negative if the two prompts were swapped)."""
    new, old = ({s["sample_id"]: s for s in x} for x in (tokens, totals))
    a = np.array([[sum(new[r["sample_id"]][f"given_{c}"]) for c in ("en", "he")] for r in rows])
    b = np.array([[old[r["sample_id"]][f"logp_given_{c}"] for c in ("en", "he")] for r in rows])
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    out = {"given_en": corr(a[:, 0], b[:, 0]), "given_he": corr(a[:, 1], b[:, 1]),
           "ratio": corr(a[:, 0] - a[:, 1], b[:, 0] - b[:, 1])}
    if not (min(out["given_en"], out["given_he"]) > 0.999 and out["ratio"] > 0.95):
        raise ValueError(f"the token scores do not match the f16 totals: {out}")
    return out


def choose(report: dict) -> str:
    mean = lambda s: np.mean([r[s]["auc"] for r in report.values()])
    tests = [r["f17"]["vs_f12_all"] for r in report.values()]
    gain = any(t["diff"] > 0 and t["p_holm"] < 0.05 for t in tests)
    loss = any(t["diff"] < 0 and t["p_holm"] < 0.05 for t in tests)
    return "f17" if mean("f17") > mean("f12_all") and gain and not loss else "f12_all"


def to_markdown(report: dict, chosen: str, match: dict) -> str:
    cell = lambda x: f"{x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
    md = ["# Token-level likelihood features (f17): train only", "",
          "Out-of-fold scores on the c3 train part; **the test set was not used**. Rules and definitions: docstring of "
          "`src/evaluation/token_llr.py`, fixed before the run. AUC with 95% bootstrap intervals over prompts; `Holm` = "
          "p corrected over the two generators. Sets without a Holm p are descriptive.", "",
          f"Model: `{f16.MODELS[MODEL][0]}` in 8 bits. Correlation of the summed token scores with the f16 totals: "
          f"{match['given_en']:.4f} and {match['given_he']:.4f} given the English and the Hebrew prompt, "
          f"{match['ratio']:.3f} for the ratio.", "", f"Chosen by the rule: **{chosen}**.", "",
          "| generator | features | AUC | minus f12_all [95% CI] | Holm p | length-matched AUC | "
          "labels swapped: mean (range) |", "|---|---|---|---|---|---|---|"]
    for g, sets in report.items():
        for name, r in sets.items():
            v, s = r.get("vs_f12_all"), r["shuffled"]
            diff = f"{v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" if v else "-"
            p = f"{v['p_holm']:.3f}" if v and "p_holm" in v else "-"
            md.append(f"| {g} | {name} | {cell(r)} | {diff} | {p} | {cell(r['matched'])} | "
                      f"{s['mean']:.3f} ({s['min']:.3f} to {s['max']:.3f}) |")
    return "\n".join(md) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--score", choices=KEYS, help="save token scores under one model (the large ones need a GPU)")
    what.add_argument("--out", type=Path, help="output prefix (.json, .md) of the comparison on train")
    ap.add_argument("--split", choices=SPLITS, default="train", help="answers to score (with --score)")
    args = ap.parse_args()
    if args.score:
        path = token_path(args.score, args.split)
        if path.exists():
            ap.error(f"{path} exists already")
        score(load_split(args.split), path, f12.load_default if args.score == QWEN_SMALL else f16.loader(args.score))
        return 0
    rows = load(f12.TRAIN)
    path = token_path(MODEL, "train")
    if not path.exists():
        ap.error(f"run --score {MODEL} first, missing: {path}")
    prompt_he = {p["prompt_id"]: p["prompt_he"] for p in load(f12.PROMPTS)}
    blocks = {"surface": np.array([pa.artifact_features(r["response"]) for r in rows]),
              "echo": np.array([f12.echo_features(r["response"], prompt_he[r["prompt_id"]]) for r in rows]),
              "llr": f12.cached_llr(rows, d.PRED / "f12_llr_train.jsonl"),
              **{m: f12.cached_llr(rows, f16.llr_path(m)) for m in f16.MODELS}}
    diffs = load_diffs(rows, path)
    match = check_totals(rows, load(path), load(f16.llr_path(MODEL)))
    blocks["tokens"] = np.array([token_features(x) for x in diffs])
    report = {}
    for g in d.GENS:
        at = [i for i, r in enumerate(rows) if r["generator"] == g]
        report[g], _ = f12.analyse([rows[i] for i in at], {k: v[at] for k, v in blocks.items()}, SETS, "f12_all")
    d.add_holm([r["f17"]["vs_f12_all"] for r in report.values()])
    chosen = choose(report)
    args.out.with_suffix(".json").write_text(
        json.dumps({"chosen": chosen, "total_correlation": match, "generators": report}, indent=1), encoding="utf-8")
    md = to_markdown(report, chosen, match)
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
