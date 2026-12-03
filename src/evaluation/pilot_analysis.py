"""Pilot analysis (task b5): is there a detectable prompt-language signal?

Reads the generation records of one run (one JSONL file per generator) and reports:
  1. Data quality per generator and condition (failures, no Hebrew, over 280 chars, ...).
  2. Surface statistics per condition and paired tests between the conditions of each prompt.
  3. Classifiers evaluated with grouped cross-validation (folds split by prompt id, so the
     two answers to one source prompt are never split between train and test):
       - artifacts-only logistic regression (length, Latin ratio, emoji, line breaks, ...)
       - TF-IDF character n-grams + logistic regression
       - TF-IDF word n-grams + logistic regression
     with ROC AUC and a bootstrap 95% CI over prompts, plus paired accuracy (share of
     prompts where the English-prompt answer gets the higher score).
  4. Transfer between generators (train on one, test on the other).
  5. AUC per task type for the best text model.

Usage:
  python -m src.evaluation.pilot_analysis --run-dir data/raw/generations/b5_pilot \
      --out results/metrics/b5_pilot
  # Ablation: Hebrew prompt without "ענה בעברית" (D-022 form) vs the English prompt.
  python -m src.evaluation.pilot_analysis \
      --run-dir data/raw/generations/b5_pilot data/raw/generations/b5_ablation \
      --negative he_prompt_no_lang --out results/metrics/b5_ablation
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

POSITIVE = "en_suffix"  # label 1: cross-lingual prompt (English + "Answer in Hebrew")
NEGATIVE = "he_prompt"  # label 0; set to "he_prompt_no_lang" for the ablation
CONDITIONS = (NEGATIVE, POSITIVE)
SEED = 20261202
N_FOLDS = 5
N_BOOT = 2000

LATIN = re.compile(r"[A-Za-z]")
HEBREW = re.compile(r"[א-ת]")
DIGIT = re.compile(r"\d")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
MARKDOWN = re.compile(r"\*\*|^#+\s|^\s*[-*•]\s", re.MULTILINE)
NUMBERED = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)


def set_negative(condition: str) -> None:
    global NEGATIVE, CONDITIONS
    NEGATIVE = condition
    CONDITIONS = (NEGATIVE, POSITIVE)


def load_run(run_dirs: list[Path]) -> dict[str, list[dict]]:
    """Records per generator, from one or more run directories (e.g. pilot + ablation)."""
    runs: dict[str, list[dict]] = {}
    for run_dir in run_dirs:
        for path in sorted(Path(run_dir).glob("*.jsonl")):
            rows = [json.loads(line) for line in path.open(encoding="utf-8")]
            runs.setdefault(path.stem, []).extend(rows)
    return runs


HEBREW_ONLY = False  # set by --hebrew-only: drop prompts with a non-Hebrew answer


def is_hebrew_answer(r: dict) -> bool:
    c = r.get("checks") or {}
    return not c.get("no_hebrew", False) and c.get("hebrew_letters", 0) >= c.get("latin_letters", 0)


def ok_rows(rows: list[dict]) -> list[dict]:
    """Keep answered samples whose prompt has an ok answer in both conditions
    (and, with --hebrew-only, whose two answers are both mainly in Hebrew)."""
    good = [r for r in rows if r["status"] == "ok" and r["condition"] in CONDITIONS
            and (not HEBREW_ONLY or is_hebrew_answer(r))]
    by_prompt: dict[str, set] = {}
    for r in good:
        by_prompt.setdefault(r["prompt_id"], set()).add(r["condition"])
    paired = {p for p, cs in by_prompt.items() if len(cs) == 2}
    return [r for r in good if r["prompt_id"] in paired]


def artifact_features(text: str) -> list[float]:
    n = max(len(text), 1)
    words = text.split()
    return [
        len(text),
        len(words),
        len(LATIN.findall(text)) / n,
        len(HEBREW.findall(text)) / n,
        len(DIGIT.findall(text)) / n,
        float(bool(EMOJI.search(text))),
        text.count("\n"),
        float(bool(MARKDOWN.search(text))),
        float(bool(NUMBERED.search(text))),
        text.count(",") / n,
        float(text.rstrip().endswith((".", "!", "?"))),
        float(len(text) > 280),
    ]


ARTIFACT_NAMES = ["chars", "words", "latin_ratio", "hebrew_ratio", "digit_ratio", "emoji",
                  "line_breaks", "markdown", "numbered_list", "comma_ratio", "final_punct", "over_280"]


def models() -> dict:
    return {
        "artifacts_lr": None,  # built from artifact features, see fit_predict
        "tfidf_char_lr": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=2000, C=1.0)),
        "tfidf_word_lr": make_pipeline(
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                            token_pattern=r"(?u)\b\w+\b"),
            LogisticRegression(max_iter=2000, C=1.0)),
    }


def fit_predict(name: str, train_texts, train_y, test_texts) -> np.ndarray:
    if name == "artifacts_lr":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(np.array([artifact_features(t) for t in train_texts]), train_y)
        return clf.predict_proba(np.array([artifact_features(t) for t in test_texts]))[:, 1]
    clf = models()[name]
    clf.fit(train_texts, train_y)
    return clf.predict_proba(test_texts)[:, 1]


def grouped_cv_scores(rows: list[dict], name: str) -> np.ndarray:
    texts = [r["response"] for r in rows]
    y = np.array([int(r["condition"] == POSITIVE) for r in rows])
    groups = np.array([r["prompt_id"] for r in rows])
    scores = np.zeros(len(rows))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(texts, y, groups):
        scores[te] = fit_predict(name, [texts[i] for i in tr], y[tr], [texts[i] for i in te])
    return scores


def auc_with_ci(rows: list[dict], scores: np.ndarray) -> dict:
    y = np.array([int(r["condition"] == POSITIVE) for r in rows])
    groups = np.array([r["prompt_id"] for r in rows])
    auc = roc_auc_score(y, scores)
    uniq = np.unique(groups)
    index = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        pick = np.concatenate([index[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(set(y[pick])) == 2:
            boot.append(roc_auc_score(y[pick], scores[pick]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # paired accuracy: per prompt and generator, does the English-prompt answer score higher?
    # Keyed by generator too, so pooled rows give one pair per generator instead of
    # overwriting one generator's scores with the other's.
    by_prompt: dict[tuple, dict] = {}
    for r, s in zip(rows, scores):
        by_prompt.setdefault((r.get("generator"), r["prompt_id"]), {})[r["condition"]] = s
    pairs = [(v[POSITIVE], v[NEGATIVE]) for v in by_prompt.values()]
    paired_acc = float(np.mean([e > h for e, h in pairs]) + 0.5 * np.mean([e == h for e, h in pairs]))
    return {"auc": round(float(auc), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)],
            "paired_accuracy": round(paired_acc, 3), "n_answers": len(rows), "n_prompts": len(uniq)}


def quality(rows: list[dict]) -> dict:
    out = {}
    for cond in CONDITIONS:
        rs = [r for r in rows if r["condition"] == cond]
        ok = [r for r in rs if r["status"] == "ok"]
        chk = [r.get("checks") or {} for r in ok]
        lens = [c.get("chars", 0) for c in chk]
        out[cond] = {
            "samples": len(rs),
            "ok": len(ok),
            "no_hebrew": sum(c.get("no_hebrew", False) for c in chk),
            "over_280": sum(c.get("over_280", False) for c in chk),
            "with_latin": sum(c.get("latin_letters", 0) > 0 for c in chk),
            "emoji": sum(c.get("emoji", False) for c in chk),
            "multi_line": sum(c.get("line_breaks", 0) > 0 for c in chk),
            "markdown": sum(bool(MARKDOWN.search(r["response"] or "")) for r in ok),
            "chars_mean": round(float(np.mean(lens)), 1) if lens else None,
            "chars_median": float(np.median(lens)) if lens else None,
            "retried": sum(len(r.get("attempts") or []) > 1 for r in rs),
        }
    return out


def paired_tests(rows: list[dict]) -> dict:
    by_prompt: dict[str, dict] = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], {})[r["condition"]] = artifact_features(r["response"])
    pairs = [v for v in by_prompt.values() if len(v) == 2]
    out = {}
    for i, name in enumerate(ARTIFACT_NAMES):
        h = np.array([p[NEGATIVE][i] for p in pairs])
        e = np.array([p[POSITIVE][i] for p in pairs])
        d = e - h
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(wilcoxon(e, h, zero_method="zsplit").pvalue)
        out[name] = {"mean_he": round(float(h.mean()), 4), "mean_en": round(float(e.mean()), 4),
                     "mean_diff_en_minus_he": round(float(d.mean()), 4), "wilcoxon_p": p}
    return out


def transfer(runs: dict[str, list[dict]], name: str) -> dict:
    out = {}
    for src, src_rows in runs.items():
        for dst, dst_rows in runs.items():
            if src == dst:
                continue
            y_src = np.array([int(r["condition"] == POSITIVE) for r in src_rows])
            scores = fit_predict(name, [r["response"] for r in src_rows], y_src,
                                 [r["response"] for r in dst_rows])
            out[f"{src}->{dst}"] = auc_with_ci(dst_rows, scores)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--hebrew-only", action="store_true",
                        help="drop prompts where either answer is not mainly in Hebrew")
    parser.add_argument("--negative", default="he_prompt",
                        help="label-0 condition (he_prompt, or he_prompt_no_lang for the ablation)")
    parser.add_argument("--out", type=Path, required=True, help="output prefix (.json and .md)")
    args = parser.parse_args()

    set_negative(args.negative)
    global HEBREW_ONLY
    HEBREW_ONLY = args.hebrew_only
    raw = load_run(args.run_dir)
    runs = {g: ok_rows(rows) for g, rows in raw.items()}
    report = {"run_dir": " + ".join(str(d) for d in args.run_dir), "positive_label": POSITIVE,
              "negative_label": NEGATIVE, "hebrew_only": HEBREW_ONLY, "folds": N_FOLDS,
              "bootstrap": N_BOOT, "seed": SEED, "generators": {}}
    names = list(models())
    for gen, rows in runs.items():
        g = {"quality": quality(raw[gen]), "paired_tests": paired_tests(rows), "classifiers": {}}
        best, best_scores = None, None
        for name in names:
            scores = grouped_cv_scores(rows, name)
            g["classifiers"][name] = auc_with_ci(rows, scores)
            if name != "artifacts_lr" and (best is None or g["classifiers"][name]["auc"] > g["classifiers"][best]["auc"]):
                best, best_scores = name, scores
        g["best_text_model"] = best
        g["by_task_type"] = {}
        for task in sorted({r["task_type"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["task_type"] == task]
            g["by_task_type"][task] = auc_with_ci([rows[i] for i in idx], best_scores[idx])
        report["generators"][gen] = g
    if len(runs) > 1:
        report["transfer"] = {name: transfer(runs, name) for name in names}
    if len(runs) > 1:
        pooled = [r for rows in runs.values() for r in rows]
        report["joint"] = {name: auc_with_ci(pooled, grouped_cv_scores(pooled, name)) for name in names}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    args.out.with_suffix(".md").write_text(to_markdown(report))
    print(to_markdown(report))
    return 0


def fmt(m: dict) -> str:
    return f"{m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] | {m['paired_accuracy']:.3f}"


def to_markdown(rep: dict) -> str:
    out = [f"# Pilot analysis ({rep['run_dir']})", "",
           f"Label 1 = `{rep['positive_label']}` (English prompt + \"Answer in Hebrew\"), "
           f"label 0 = `{rep.get('negative_label', 'he_prompt')}`"
           f"{' (prompts with a non-Hebrew answer dropped)' if rep.get('hebrew_only') else ''}. "
           f"{rep['folds']}-fold cross-validation grouped by prompt id; AUC with a {rep['bootstrap']}-sample "
           "bootstrap 95% CI over prompts; paired accuracy = share of prompts where the English-prompt "
           "answer gets the higher score.", ""]
    for gen, g in rep["generators"].items():
        out += [f"## {gen}", "", "### Data quality", "",
                "| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, q in g["quality"].items():
            out.append(f"| {c} | {q['samples']} | {q['ok']} | {q['no_hebrew']} | {q['over_280']} | {q['with_latin']} | "
                       f"{q['emoji']} | {q['multi_line']} | {q['markdown']} | {q['chars_mean']} | {q['chars_median']} | {q['retried']} |")
        out += ["", f"### Paired differences ({POSITIVE} minus {NEGATIVE} answer, Wilcoxon signed-rank)", "",
                f"| feature | mean {NEGATIVE} | mean {POSITIVE} | mean diff | p |", "|---|---|---|---|---|"]
        for f, t in g["paired_tests"].items():
            out.append(f"| {f} | {t['mean_he']} | {t['mean_en']} | {t['mean_diff_en_minus_he']} | {t['wilcoxon_p']:.2g} |")
        out += ["", "### Classifiers (AUC [95% CI] | paired accuracy)", "", "| model | result |", "|---|---|"]
        for m, r in g["classifiers"].items():
            out.append(f"| {m} | {fmt(r)} |")
        out += ["", f"### By task type ({g['best_text_model']})", "", "| task type | result | prompts |", "|---|---|---|"]
        for t, r in g["by_task_type"].items():
            out.append(f"| {t} | {fmt(r)} | {r['n_prompts']} |")
        out.append("")
    if "joint" in rep:
        out += ["## Joint model (all generators pooled, grouped CV)", "", "| model | result |", "|---|---|"]
        for m, r in rep["joint"].items():
            out.append(f"| {m} | {fmt(r)} |")
        out.append("")
    if "transfer" in rep:
        out += ["## Transfer between generators (train -> test)", "", "| model | direction | result |", "|---|---|---|"]
        for m, d in rep["transfer"].items():
            for k, r in d.items():
                out.append(f"| {m} | {k} | {fmt(r)} |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(main())
