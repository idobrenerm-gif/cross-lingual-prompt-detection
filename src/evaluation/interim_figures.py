"""Figure for the interim deck: test AUC of the d3 baselines and d4 DictaBERT on the c3 split.

Usage (from the repo root):
    python -m src.evaluation.interim_figures

Reads results/metrics/d3_baselines.json and d4_dictabert.json (nothing is recomputed)
and writes visuals/result_figures/d4_auc_by_method.png, drawn like the pilot's
pilot_auc_by_method.png so the two can be compared.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src.evaluation.pilot_figures import GENERATORS, REPO_ROOT, dot_rows, legend, load, reference_lines, save, style

METHODS = [  # (label, file, key); key None = BERT results file
    ("Artifacts (length, script ratios) + LR", "d3_baselines", "artifacts_lr"),
    ("TF-IDF characters + LR", "d3_baselines", "tfidf_char_lr"),
    ("TF-IDF words + LR", "d3_baselines", "tfidf_word_lr"),
    ("DictaBERT, fine-tuned", "d4_dictabert", None),
]


def test_result(name: str, generator: str, key: str | None) -> dict:
    """Test-set AUC and CI of one method for one generator."""
    data = load(name)["results"][generator]
    return data if key is None else data[key]["test"]


def rows() -> list[tuple[str, dict[str, dict]]]:
    return [(label, {g: test_result(name, g, key) for g in GENERATORS}) for label, name, key in METHODS]


def fig_methods() -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    reference_lines(ax)
    dot_rows(ax, rows())
    ax.set_xlabel("Test AUC with 95% CI (c3 test set, 298 prompts)", color="#191919")
    fig.subplots_adjust(left=0.36, right=0.97, top=0.95, bottom=0.27)
    legend(fig)
    return save(fig, "d4_auc_by_method.png")


if __name__ == "__main__":
    print(fig_methods().relative_to(REPO_ROOT))
