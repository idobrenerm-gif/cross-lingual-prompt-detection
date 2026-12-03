"""Tests for the d2 diversity helpers (no model download, no real data needed)."""
import numpy as np
import pandas as pd

from src.evaluation import diversity as dv
from src.evaluation import eda


def test_normalize_and_tokenize():
    assert dv.normalize("בירת צרפת היא פריז!") == dv.normalize("  בירת צרפת  היא פריז. ")
    assert dv.tokenize("צה\"ל ו-City Lights, 1921.") == ["צה\"ל", "ו-city", "lights", "1921"]


def test_distinct_n():
    toks = ["a", "b", "a", "b"]
    assert dv.distinct_n(toks, 1) == 0.5
    assert dv.distinct_n(toks, 2) == 2 / 3  # (a,b) (b,a) (a,b)


def test_lexical_table_uses_the_same_k_for_every_group():
    rows = []
    for i in range(50):
        for gen in eda.GENERATORS:
            for cond in eda.CONDITIONS:
                # E answers repeat one word, H answers use new words: H must look more varied.
                text = "מילה " * 5 if cond == eda.E else " ".join(f"w{i}x{j}" for j in range(5))
                rows.append({"generator": gen, "condition": cond, "response": text})
    t = dv.lexical_table(pd.DataFrame(rows), n_samples=20)
    assert t["k"].nunique() == 1
    h = t[t["condition"] == eda.H]["ttr"].min()
    e = t[t["condition"] == eda.E]["ttr"].max()
    assert h > 0.9 and e < 0.05


def _toy(n_prompts=30, dim=16, seed=0, separate=False):
    """Two generators x two conditions; H and E of one prompt are close in embedding space.
    With separate=True, E answers get an extra shared direction."""
    rng = np.random.default_rng(seed)
    rows, vecs = [], []
    for gen in eda.GENERATORS:
        for i in range(n_prompts):
            base = rng.normal(size=dim)
            for cond in eda.CONDITIONS:
                v = base + 0.05 * rng.normal(size=dim)
                if separate and cond == eda.E:
                    v[0] += 8.0
                vecs.append(v / np.linalg.norm(v))
                rows.append({"sample_id": f"{gen}_{i}_{cond}", "prompt_id": f"p{i}", "generator": gen,
                             "condition": cond, "task_type": "open_qa",
                             "split": "test" if i < 5 else "train", "response": f"answer {i} {cond}"})
    return pd.DataFrame(rows), np.array(vecs, dtype=np.float32)


def test_near_duplicates_separate_same_prompt_pairs_from_cross_prompt_pairs():
    df, emb = _toy()
    # Plant one cross-prompt, cross-split near duplicate: gpt p0/H == gpt p10/H.
    a = df.index[(df["generator"] == "gpt-5-mini") & (df["prompt_id"] == "p0") & (df["condition"] == eda.H)][0]
    b = df.index[(df["generator"] == "gpt-5-mini") & (df["prompt_id"] == "p10") & (df["condition"] == eda.H)][0]
    emb[b] = emb[a]
    t = dv.near_duplicate_table(df, emb, thresholds=(0.95,)).set_index("generator")
    assert t.loc["gpt-5-mini", "pairs_same_prompt"] >= 29
    assert t.loc["gpt-5-mini", "pairs_across_prompts"] >= 1
    assert t.loc["gpt-5-mini", "across_train_test"] >= 1
    assert t.loc["nemotron", "pairs_across_prompts"] == 0


def test_exact_duplicate_groups_flags_same_prompt_pairs():
    df = pd.DataFrame([
        {"generator": "g", "prompt_id": "p1", "condition": eda.H, "split": "train", "response": "פריז."},
        {"generator": "g", "prompt_id": "p1", "condition": eda.E, "split": "train", "response": "פריז"},
        {"generator": "g", "prompt_id": "p2", "condition": eda.H, "split": "train", "response": "רומא"},
    ])
    g = dv.exact_duplicate_groups(df)
    assert len(g) == 1 and bool(g["same_prompt_only"].iloc[0])


def test_knn_share_is_half_when_mixed_and_high_when_separated():
    df, emb = _toy(n_prompts=60)
    mixed = dv.knn_label_share(df, emb, k=5)["same_condition_share"]
    assert mixed.between(0.3, 0.7).all()
    df, emb = _toy(n_prompts=60, separate=True)
    assert (dv.knn_label_share(df, emb, k=5)["same_condition_share"] > 0.75).all()


def test_pair_similarity_same_prompt_is_higher():
    df, emb = _toy()
    p = dv.pair_similarity(df, emb)
    assert len(p) == 2 * 30
    assert (p["same_prompt"] > p["different_prompts"]).mean() > 0.95


def test_mean_pairwise_cosine():
    emb = np.array([[1, 0], [1, 0], [0, 1]], dtype=float)
    assert np.isclose(dv.mean_pairwise_cosine(emb), 1 / 3)
