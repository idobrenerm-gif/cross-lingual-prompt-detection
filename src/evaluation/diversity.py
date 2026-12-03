"""Diversity analysis of the c3 dataset (task d2).

Used by the second part of notebooks/01_data_exploration.ipynb. Three questions:

1. Duplicates: are answers repeated, exactly (after normalization) or nearly
   (high cosine similarity of sentence embeddings)? Pairs inside one prompt
   (H and E of the same prompt) are expected to be similar and are reported
   apart from pairs across different prompts. Train-test pairs are a leakage check.
2. Vocabulary: how varied are the words? Type-token ratio (TTR) and distinct-n
   are computed on samples of a fixed number of tokens, because TTR falls as the
   text gets longer and Nemotron's answers to Hebrew prompts are longer (d1).
3. Embeddings: do the H and E answers fall in different regions? Measured with a
   nearest-neighbour label share (answers of the same prompt excluded) and shown
   with UMAP.

Rule (D-040): duplicate counts and the leakage check use both splits; every
comparison between the labels (H vs E) uses the train split only.

Embeddings: intfloat/multilingual-e5-base (a multilingual sentence encoder that
covers Hebrew). It is not one of our judges (DictaBERT, AlephBERT), so the picture
does not come from a model we later train. Vectors are L2-normalized, so the dot
product is the cosine similarity.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.eda import CONDITIONS, GENERATORS, REPO_ROOT, E, H

EMBED_MODEL = "intfloat/multilingual-e5-base"
E5_PREFIX = "query: "  # e5 models expect a prefix; "query:" is the symmetric-task choice
CACHE_DIR = REPO_ROOT / "data" / "processed" / "d2"  # git-ignored, rebuilt in a few minutes
NEAR_DUP_THRESHOLDS = (0.90, 0.95, 0.98)

TOKEN = re.compile(r"[^\W_]+(?:['’\"״׳-][^\W_]+)*")
PUNCT = re.compile(r"[^\w\s]")


# --- text helpers -----------------------------------------------------------------

def normalize(text: str) -> str:
    """Lowercase, drop punctuation and collapse white space (for exact-duplicate checks)."""
    return " ".join(PUNCT.sub(" ", text.lower()).split())


def tokenize(text: str) -> list[str]:
    """Word tokens (Hebrew, Latin or digits); Hebrew quote marks inside a word are kept."""
    return [t.lower() for t in TOKEN.findall(text)]


# --- 1. exact duplicates -------------------------------------------------------------

def exact_duplicate_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Groups of answers from the same generator with the same normalized text.

    One row per group: how many answers, prompts and splits it spans, and whether it is
    only an H = E pair inside one prompt (`same_prompt_only`)."""
    d = df.assign(norm=df["response"].map(normalize))
    rows = []
    for (gen, norm), g in d.groupby(["generator", "norm"]):
        if len(g) < 2:
            continue
        rows.append({"generator": gen, "text": g["response"].iloc[0][:80], "answers": len(g),
                     "prompts": g["prompt_id"].nunique(), "splits": ", ".join(sorted(set(g["split"]))),
                     "conditions": ", ".join(sorted(set(g["condition"]))),
                     "same_prompt_only": g["prompt_id"].nunique() == 1})
    cols = ["generator", "text", "answers", "prompts", "splits", "conditions", "same_prompt_only"]
    return pd.DataFrame(rows, columns=cols)


# --- embeddings ----------------------------------------------------------------------

def embed(texts: list[str], model_name: str = EMBED_MODEL, batch_size: int = 32) -> np.ndarray:
    """L2-normalized sentence embeddings (float32)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    vecs = model.encode([E5_PREFIX + t for t in texts], batch_size=batch_size,
                        normalize_embeddings=True, show_progress_bar=True)
    return np.asarray(vecs, dtype=np.float32)


def load_or_embed(df: pd.DataFrame, cache_dir: Path = CACHE_DIR,
                  model_name: str = EMBED_MODEL) -> np.ndarray:
    """Embeddings in the row order of `df`, cached by sample id."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = model_name.split("/")[-1]
    vec_path, ids_path = cache_dir / f"{tag}.npy", cache_dir / f"{tag}_ids.txt"
    if vec_path.exists() and ids_path.exists():
        ids = ids_path.read_text(encoding="utf-8").splitlines()
        vecs = np.load(vec_path)
        index = {s: i for i, s in enumerate(ids)}
        if all(s in index for s in df["sample_id"]):
            return vecs[[index[s] for s in df["sample_id"]]]
    vecs = embed(df["response"].tolist(), model_name)
    np.save(vec_path, vecs)
    ids_path.write_text("\n".join(df["sample_id"]), encoding="utf-8")
    return vecs


# --- 1b. near duplicates -------------------------------------------------------------

def similar_pairs(df: pd.DataFrame, emb: np.ndarray, threshold: float) -> pd.DataFrame:
    """All pairs of answers from the same generator with cosine >= threshold.

    `df` and `emb` share the row order. Each pair says whether it is inside one prompt,
    and whether it crosses the train/test split."""
    df = df.reset_index(drop=True)
    rows = []
    for gen in GENERATORS:
        idx = np.flatnonzero(df["generator"].to_numpy() == gen)
        sims = emb[idx] @ emb[idx].T
        a, b = np.nonzero(np.triu(sims >= threshold, k=1))
        for i, j in zip(idx[a], idx[b]):
            ri, rj = df.loc[i], df.loc[j]
            rows.append({"generator": gen, "cosine": float(emb[i] @ emb[j]),
                         "same_prompt": ri["prompt_id"] == rj["prompt_id"],
                         "cross_split": ri["split"] != rj["split"],
                         "prompt_a": ri["prompt_id"], "prompt_b": rj["prompt_id"],
                         "condition_a": ri["condition"], "condition_b": rj["condition"],
                         "text_a": ri["response"], "text_b": rj["response"]})
    cols = ["generator", "cosine", "same_prompt", "cross_split", "prompt_a", "prompt_b",
            "condition_a", "condition_b", "text_a", "text_b"]
    return pd.DataFrame(rows, columns=cols)


def near_duplicate_table(df: pd.DataFrame, emb: np.ndarray,
                         thresholds=NEAR_DUP_THRESHOLDS) -> pd.DataFrame:
    """Per generator and threshold: pairs inside a prompt, pairs across prompts, and
    cross-prompt pairs that cross the train/test split (leakage)."""
    pairs = similar_pairs(df, emb, min(thresholds))
    rows = []
    for gen in GENERATORS:
        for t in thresholds:
            p = pairs[(pairs["generator"] == gen) & (pairs["cosine"] >= t)]
            across = p[~p["same_prompt"]]
            rows.append({"generator": gen, "threshold": t,
                         "pairs_same_prompt": int(p["same_prompt"].sum()),
                         "pairs_across_prompts": len(across),
                         "answers_in_across_pairs": len(set(zip(across["prompt_a"], across["condition_a"]))
                                                        | set(zip(across["prompt_b"], across["condition_b"]))),
                         "across_train_test": int(across["cross_split"].sum())})
    return pd.DataFrame(rows)


# --- 2. vocabulary -------------------------------------------------------------------

def _sample_tokens(token_lists: list[list[str]], k: int, rng: np.random.Generator) -> list[str]:
    """Tokens of answers drawn at random (without replacement) until k tokens are reached."""
    out: list[str] = []
    for i in rng.permutation(len(token_lists)):
        out.extend(token_lists[i])
        if len(out) >= k:
            return out[:k]
    raise ValueError(f"only {len(out)} tokens available, {k} requested")


def distinct_n(tokens: list[str], n: int) -> float:
    """Share of distinct n-grams among all n-grams (n=1 is the type-token ratio).
    n-grams are taken over the concatenated sample, so a few cross answer borders."""
    grams = list(zip(*(tokens[i:] for i in range(n))))
    return len(set(grams)) / max(len(grams), 1)


def lexical_diversity(token_lists: list[list[str]], k: int, n_samples: int = 200,
                      seed: int = 0) -> dict:
    """TTR (distinct-1) and distinct-2 on random samples of exactly k tokens.
    Returns the mean over samples and a 95% interval (2.5 and 97.5 percentiles)."""
    rng = np.random.default_rng(seed)
    d1, d2 = [], []
    for _ in range(n_samples):
        toks = _sample_tokens(token_lists, k, rng)
        d1.append(distinct_n(toks, 1))
        d2.append(distinct_n(toks, 2))
    d1, d2 = np.array(d1), np.array(d2)
    return {"ttr": float(d1.mean()), "ttr_lo": float(np.percentile(d1, 2.5)),
            "ttr_hi": float(np.percentile(d1, 97.5)),
            "distinct2": float(d2.mean()), "distinct2_lo": float(np.percentile(d2, 2.5)),
            "distinct2_hi": float(np.percentile(d2, 97.5))}


def lexical_table(df: pd.DataFrame, k: int | None = None, n_samples: int = 200,
                  seed: int = 0) -> pd.DataFrame:
    """Lexical diversity per generator and condition, every group sampled at the same k
    tokens (default: a third of the smallest group, so the random samples differ enough
    for the interval to show sampling variation)."""
    toks = {(g, c): [tokenize(t) for t in sub["response"]]
            for (g, c), sub in df.groupby(["generator", "condition"])}
    if k is None:
        k = min(sum(map(len, v)) for v in toks.values()) // 3
    rows = []
    for (g, c), tl in toks.items():
        rows.append({"generator": g, "condition": c, "answers": len(tl),
                     "tokens_total": sum(map(len, tl)),
                     "types_total": len({t for x in tl for t in x}), "k": k,
                     **lexical_diversity(tl, k, n_samples, seed)})
    return pd.DataFrame(rows)


# --- 3. semantic spread and separation -----------------------------------------------

def mean_pairwise_cosine(emb: np.ndarray) -> float:
    """Mean cosine over all distinct pairs (lower = more varied answers)."""
    n = len(emb)
    s = emb.sum(axis=0)
    return float((s @ s - n) / (n * (n - 1)))


def pair_similarity(df: pd.DataFrame, emb: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """Per generator: cosine of H vs E of the same prompt, and of H vs E of two random
    different prompts (a baseline for "unrelated answers"). One row per prompt."""
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows = []
    for gen in GENERATORS:
        sub = df[df["generator"] == gen]
        h_row = dict(zip(sub.loc[sub["condition"] == H, "prompt_id"], sub.index[sub["condition"] == H]))
        e_row = dict(zip(sub.loc[sub["condition"] == E, "prompt_id"], sub.index[sub["condition"] == E]))
        prompts = sorted(set(h_row) & set(e_row))
        hv = emb[[h_row[p] for p in prompts]]
        ev = emb[[e_row[p] for p in prompts]]
        same = (hv * ev).sum(axis=1)
        shift = rng.permutation(len(prompts))
        shift = np.where(shift == np.arange(len(prompts)), (shift + 1) % len(prompts), shift)
        other = (hv * ev[shift]).sum(axis=1)
        task = sub.drop_duplicates("prompt_id").set_index("prompt_id").loc[prompts, "task_type"]
        rows.append(pd.DataFrame({"generator": gen, "prompt_id": prompts, "task_type": task.to_numpy(),
                                  "same_prompt": same, "different_prompts": other}))
    return pd.concat(rows, ignore_index=True)


def cross_split_prompt_pairs(df: pd.DataFrame, emb: np.ndarray, threshold: float = 0.95) -> pd.DataFrame:
    """Distinct (train prompt, test prompt) pairs whose answers have cosine >= threshold,
    with the English prompt texts, to read whether the prompts themselves are paraphrases."""
    p = similar_pairs(df, emb, threshold)
    p = p[~p["same_prompt"] & p["cross_split"]]
    if p.empty:
        return pd.DataFrame(columns=["prompt_a", "prompt_b", "max_cosine", "answer_pairs",
                                     "prompt_text_a", "prompt_text_b"])
    split = df.drop_duplicates("prompt_id").set_index("prompt_id")["split"]
    text = (df[df["condition"] == E].drop_duplicates("prompt_id").set_index("prompt_id")["prompt_text"]
            .str.replace(r"\s*Keep the answer under 280 characters\. Answer in Hebrew\.\s*$", "", regex=True))
    key = [tuple(sorted((a, b), key=lambda x: split[x] != "train")) for a, b in zip(p["prompt_a"], p["prompt_b"])]
    g = (p.assign(train_prompt=[k[0] for k in key], test_prompt=[k[1] for k in key])
          .groupby(["train_prompt", "test_prompt"])["cosine"].agg(max_cosine="max", answer_pairs="size")
          .reset_index().sort_values("max_cosine", ascending=False))
    g["train_prompt_text"] = g["train_prompt"].map(text)
    g["test_prompt_text"] = g["test_prompt"].map(text)
    return g.reset_index(drop=True)


def nearest_other_prompt(df: pd.DataFrame, emb: np.ndarray) -> pd.DataFrame:
    """For every answer: the cosine of its most similar answer from a *different* prompt
    (same generator), and that answer's text. High values mark near-duplicates."""
    df = df.reset_index(drop=True)
    out = []
    for gen in GENERATORS:
        idx = np.flatnonzero(df["generator"].to_numpy() == gen)
        sims = emb[idx] @ emb[idx].T
        prompts = df.loc[idx, "prompt_id"].to_numpy()
        sims[prompts[:, None] == prompts[None, :]] = -np.inf
        best = sims.argmax(axis=1)
        sub = df.loc[idx, ["sample_id", "prompt_id", "generator", "condition", "task_type",
                           "split", "response"]].copy()
        sub["nn_cosine"] = sims[np.arange(len(idx)), best]
        sub["nn_prompt_id"] = prompts[best]
        sub["nn_split"] = df.loc[idx[best], "split"].to_numpy()
        sub["nn_response"] = df.loc[idx[best], "response"].to_numpy()
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def knn_label_share(df: pd.DataFrame, emb: np.ndarray, k: int = 10, n_perm: int = 1000,
                    seed: int = 0) -> pd.DataFrame:
    """Per generator and condition: among each answer's k nearest neighbours (same
    generator, answers of the same prompt excluded), the share with the same condition.
    0.5 means H and E are fully mixed; values near 1 mean they form separate regions.

    A permutation test gives the chance level: H and E are swapped inside a random half
    of the prompts (n_perm times) and the overall share is recomputed. `p_value` is the
    one-sided share of permutations at least as high as the observed overall share."""
    df = df.reset_index(drop=True)
    rows = []
    for gen in GENERATORS:
        idx = np.flatnonzero(df["generator"].to_numpy() == gen)
        sims = emb[idx] @ emb[idx].T
        prompts = df.loc[idx, "prompt_id"].to_numpy()
        sims[prompts[:, None] == prompts[None, :]] = -np.inf  # drop self and the paired answer
        nn = np.argsort(-sims, axis=1)[:, :k]
        cond = df.loc[idx, "condition"].to_numpy()
        is_e = cond == E
        share = (is_e[nn] == is_e[:, None]).mean(axis=1)
        # Null: swap H and E inside a random half of the prompts (keeps the pairing).
        rng = np.random.default_rng(seed)
        uniq, inv = np.unique(prompts, return_inverse=True)
        null = np.empty(n_perm)
        for b in range(n_perm):
            flip = rng.random(len(uniq)) < 0.5
            e_perm = is_e ^ flip[inv]
            null[b] = (e_perm[nn] == e_perm[:, None]).mean()
        overall = float(share.mean())
        p = float((1 + (null >= overall).sum()) / (1 + n_perm))
        for c in CONDITIONS:
            m = cond == c
            rows.append({"generator": gen, "condition": c, "k": k,
                         "same_condition_share": float(share[m].mean()),
                         "overall_share": overall, "null_mean": float(null.mean()),
                         "null_95": float(np.percentile(null, 95)), "p_value": p})
    return pd.DataFrame(rows)


def opening_table(df: pd.DataFrame, n_tokens: int = 3, top: int = 10) -> pd.DataFrame:
    """Per generator and condition: the share of answers whose first n tokens are one of
    the group's `top` most common openings, and the most common opening (template check)."""
    rows = []
    for (g, c), sub in df.groupby(["generator", "condition"]):
        openings = sub["response"].map(lambda t: " ".join(tokenize(t)[:n_tokens]))
        vc = openings.value_counts()
        rows.append({"generator": g, "condition": c, "answers": len(sub),
                     "distinct_openings": int(vc.size),
                     f"share_top{top}": float(vc.head(top).sum() / len(sub)),
                     "most_common": vc.index[0], "most_common_n": int(vc.iloc[0])})
    return pd.DataFrame(rows)


def umap_2d(emb: np.ndarray, seed: int = 0, n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
    """2-D UMAP of the embeddings (cosine metric, fixed seed; the 0.5.x layout pipeline is
    pinned so the picture does not change when umap-learn changes its default)."""
    import umap

    return umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric="cosine",
                     random_state=seed, compatibility_layout=True).fit_transform(emb)
