"""Exploratory data analysis of the c3 dataset (task d1).

Used by notebooks/01_data_exploration.ipynb. Loads the c3 answers, adds simple
surface features (length, English words, openers, list format) and compares the
two prompt conditions per generator:

    he_prompt  (H): Hebrew prompt + "ענה בעברית"
    en_suffix  (E): English prompt + "Answer in Hebrew"  (label 1)

Every prompt has one answer per condition and generator, so H and E are compared
as pairs (same prompt, same generator). Differences are always E minus H.

Rule (see docs/OPEN_QUESTIONS.md): the label comparisons use the train split only,
so the test set does not shape feature choices (D-038). Counts and the leakage
checks use both splits.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
C3_DIR = REPO_ROOT / "data" / "processed" / "c3"

H, E = "he_prompt", "en_suffix"
CONDITIONS = (H, E)
CONDITION_LABELS = {H: "Hebrew prompt (H)", E: "English prompt + suffix (E)"}
GENERATORS = ("gpt-5-mini", "nemotron")
GENERATOR_LABELS = {"gpt-5-mini": "gpt-5-mini", "nemotron": "Nemotron 3.5 Super"}
TASK_TYPES = ("open_qa", "brainstorm", "short_writing")

LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
HEBREW = re.compile(r"[א-ת]")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
NUMBERED = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
BULLET = re.compile(r"^\s*[-*•]\s", re.MULTILINE)
# Fixed opener phrases ("Sure! Here is ..."), matched at the start of the answer.
OPENER_PHRASES = ("הנה", "בטח", "כמובן", "בשמחה", "ברור", "להלן", "אשמח", "Sure", "Here")
OPENER = re.compile(r"^\W*(" + "|".join(OPENER_PHRASES) + r")(?![א-תA-Za-z])")
# The answer talks about its own language ("in Hebrew").
MENTIONS_LANGUAGE = re.compile(r"עברית|Hebrew", re.IGNORECASE)

NUMERIC_FEATURES = ("chars", "words", "latin_words", "latin_ratio", "line_breaks")
BINARY_FEATURES = ("has_latin_word", "opener", "mentions_language", "numbered_list",
                   "bullet_list", "emoji", "over_280")
FEATURE_LABELS = {
    "chars": "Length (characters)",
    "words": "Length (words)",
    "latin_words": "English (Latin-script) words",
    "latin_ratio": "Share of Latin letters",
    "line_breaks": "Line breaks",
    "has_latin_word": "Has an English word",
    "opener": "Opens with a fixed phrase",
    "mentions_language": "Mentions 'Hebrew'",
    "numbered_list": "Numbered list",
    "bullet_list": "Bullet list",
    "emoji": "Has emoji",
    "over_280": "Over 280 characters",
}


def load_c3(splits: tuple[str, ...] = ("train", "test"), c3_dir: Path = C3_DIR) -> pd.DataFrame:
    rows = []
    for split in splits:
        with open(c3_dir / f"{split}.jsonl", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return pd.DataFrame(rows)


def text_features(text: str) -> dict:
    letters = len(re.findall(r"[^\W\d_]", text))
    latin_words = LATIN_WORD.findall(text)
    return {
        "chars": len(text),
        "words": len(text.split()),
        "latin_words": len(latin_words),
        "latin_ratio": len(re.findall(r"[A-Za-z]", text)) / max(letters, 1),
        "line_breaks": text.count("\n"),
        "has_latin_word": bool(latin_words),
        "opener": bool(OPENER.match(text.strip())),
        "mentions_language": bool(MENTIONS_LANGUAGE.search(text)),
        "numbered_list": bool(NUMBERED.search(text)),
        "bullet_list": bool(BULLET.search(text)),
        "emoji": bool(EMOJI.search(text)),
        "over_280": len(text) > 280,
    }


def opener_phrase(text: str) -> str | None:
    m = OPENER.match(text.strip())
    return m.group(1) if m else None


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame([text_features(t) for t in df["response"]], index=df.index)
    out = pd.concat([df, feats], axis=1)
    out["opener_phrase"] = [opener_phrase(t) for t in df["response"]]
    out["y"] = (out["condition"] == E).astype(int)
    return out


def sanity_checks(df: pd.DataFrame) -> dict:
    """Schema and leakage checks over all splits. Every value should be 0 except the counts."""
    per_prompt = df.groupby("prompt_id").size()
    splits_per_prompt = df.groupby("prompt_id")["split"].nunique()
    dup_text = df.duplicated(["generator", "response"], keep=False)
    same_answer_both_conditions = (
        df.pivot_table(index=["prompt_id", "generator"], columns="condition",
                       values="response", aggfunc="first")
        .pipe(lambda p: int((p[H] == p[E]).sum()))
    )
    train_texts = set(df.loc[df["split"] == "train", "response"])
    return {
        "answers": len(df),
        "prompts": int(df["prompt_id"].nunique()),
        "missing_values": int(df[["prompt_id", "condition", "generator", "response", "split"]]
                              .isna().sum().sum()),
        "empty_responses": int((df["response"].str.strip() == "").sum()),
        "duplicate_sample_ids": int(df["sample_id"].duplicated().sum()),
        "prompts_without_4_answers": int((per_prompt != 4).sum()),
        "prompts_in_both_splits": int((splits_per_prompt > 1).sum()),
        "test_answers_also_in_train": int(df.loc[df["split"] == "test", "response"]
                                          .isin(train_texts).sum()),
        "duplicate_answer_texts_same_generator": int(dup_text.sum()),
        "identical_H_and_E_answer": same_answer_both_conditions,
        "label_matches_condition": bool((df["label"] == df["condition"]).all()),
        "no_hebrew_answers": int((~df["response"].str.contains(HEBREW)).sum()),
    }


def counts_table(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["generator", "task_type", "split", "condition"]).size()
            .unstack(["split", "condition"]).fillna(0).astype(int))


def paired(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    """One row per (prompt, generator): the feature under H and E, and E - H."""
    p = df.pivot_table(index=["prompt_id", "generator", "task_type"], columns="condition",
                       values=feature, aggfunc="first").reset_index()
    p[H] = p[H].astype(float)
    p[E] = p[E].astype(float)
    p["diff"] = p[E] - p[H]
    return p


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_test(df: pd.DataFrame, feature: str) -> dict:
    """Mean of H, mean of E, mean paired difference (E - H) with a 95% bootstrap CI, and
    a paired test: Wilcoxon signed-rank for numeric features, exact McNemar (binomial
    test on discordant pairs) for binary ones."""
    p = paired(df, feature)
    d = p["diff"].to_numpy()
    out = {"n_pairs": len(p), "mean_H": float(p[H].mean()), "mean_E": float(p[E].mean()),
           "mean_diff": float(d.mean()), "ci95": bootstrap_ci(d)}
    if feature in BINARY_FEATURES:
        only_e, only_h = int((d > 0).sum()), int((d < 0).sum())
        out.update(only_E=only_e, only_H=only_h,
                   p_value=float(stats.binomtest(only_e, only_e + only_h).pvalue)
                   if only_e + only_h else 1.0)
    else:
        nonzero = d[d != 0]
        out["p_value"] = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
    return out


def single_feature_auc(df: pd.DataFrame, feature: str) -> float:
    """AUC of one feature used alone as a score for label E (0.5 = no signal,
    below 0.5 = the feature is higher for H)."""
    return float(roc_auc_score(df["y"], df[feature].astype(float)))


def comparison_table(df: pd.DataFrame, features=NUMERIC_FEATURES + BINARY_FEATURES) -> pd.DataFrame:
    rows = []
    for gen in GENERATORS:
        sub = df[df["generator"] == gen]
        for f in features:
            t = paired_test(sub, f)
            rows.append({"generator": gen, "feature": f, **t,
                         "auc_alone": single_feature_auc(sub, f)})
    return pd.DataFrame(rows)
