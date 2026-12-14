"""Figures for the interim deck: test AUC of the baselines (d3, e8) and d4 DictaBERT on the c3 split.

Usage (from the repo root):
    python -m src.evaluation.interim_figures

Reads results/metrics/d3_baselines.json, d4_dictabert.json and e8_checks.json (nothing is
recomputed) and writes to visuals/result_figures/:
  d4_auc_by_method.png        all methods, drawn like the pilot's pilot_auc_by_method.png
  e8_auc_by_task.png          DictaBERT (per-generator models) by task type
  e8_length_matched_auc.png   ordinary AUC vs length-matched AUC across prompts (e8_checks.py)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src.evaluation.pilot_figures import (COLORS, GENERATORS, REPO_ROOT, TEXT, TEXT_2, dot_rows, legend, load,
                                          reference_lines, save, style)

METHODS = [  # (label, file, key); key None = BERT results file
    ("Length only + LR", "e8_checks", "length_lr"),
    ("Artifacts (12 surface features) + LR", "d3_baselines", "artifacts_lr"),
    ("Artifacts + boosted trees", "e8_checks", "artifacts_hgb"),
    ("TF-IDF characters + LR", "d3_baselines", "tfidf_char_lr"),
    ("TF-IDF words + LR", "d3_baselines", "tfidf_word_lr"),
    ("DictaBERT, fine-tuned", "d4_dictabert", None),
]


def test_result(name: str, generator: str, key: str | None) -> dict:
    """Test-set AUC and CI of one method for one generator."""
    data = load(name)["baselines" if name == "e8_checks" else "results"][generator]
    return data if key is None else data[key]["test"]


def rows() -> list[tuple[str, dict[str, dict]]]:
    return [(label, {g: test_result(name, g, key) for g in GENERATORS}) for label, name, key in METHODS]


def fig_methods() -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    style(ax)
    reference_lines(ax)
    dot_rows(ax, rows())
    ax.set_xlabel("Test AUC with 95% CI (test set, 298 prompts)", color="#191919")
    fig.subplots_adjust(left=0.36, right=0.97, top=0.97, bottom=0.24)
    legend(fig)
    return save(fig, "d4_auc_by_method.png")


TASKS = [("Brainstorm", "brainstorm"), ("Open QA", "open_qa"), ("Short writing", "short_writing")]


def fig_by_task() -> Path:
    """DictaBERT, one model per generator: test AUC per task type and overall."""
    res = load("d4_dictabert")["results"]
    data = [(label, {g: res[g]["by_task_type"][key] for g in GENERATORS}) for label, key in TASKS]
    data.append(("All tasks", {g: res[g] for g in GENERATORS}))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    reference_lines(ax)
    dot_rows(ax, data)
    ax.set_xlim(0.40, 0.76)
    ax.set_xlabel("DictaBERT test AUC with 95% CI (about 99 prompts per task type)", color="#191919")
    fig.subplots_adjust(left=0.20, right=0.97, top=0.95, bottom=0.27)
    legend(fig)
    return save(fig, "e8_auc_by_task.png")


MATCHED = [("Length only + LR", "length_lr"), ("Artifacts + LR", "artifacts_lr"), ("DictaBERT", "dictabert")]


def fig_length_matched(tolerance: int = 10) -> Path:
    """Per generator and model: ordinary test AUC (hollow) and the AUC over E/H answers
    from any two prompts whose lengths differ by at most `tolerance` characters (filled)."""
    rows_ = {(r["generator"], r["tolerance"], r["model"]): r for r in load("e8_checks")["caliper_auc"]}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, gen in zip(axes, GENERATORS):
        style(ax)
        ax.axvline(0.5, color=TEXT_2, linewidth=1)
        for i, (_, model) in enumerate(MATCHED):
            for tol, dy, filled in (("none", -0.15, False), (tolerance, 0.15, True)):
                r = rows_[(gen, tol, model)]
                ax.plot(r["ci95"], [i + dy] * 2, color=COLORS[gen], linewidth=2, solid_capstyle="round",
                        alpha=1 if filled else 0.45)
                ax.plot(r["auc"], i + dy, "o", color=COLORS[gen] if filled else "white", markersize=8,
                        markeredgecolor=COLORS[gen], markeredgewidth=1.5)
                ax.annotate(f"{r['auc']:.2f}", (r["ci95"][1], i + dy), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color=TEXT)
        ax.set_yticks(range(len(MATCHED)), [label for label, _ in MATCHED])
        ax.set_ylim(len(MATCHED) - 0.5, -0.5)
        ax.set_xlim(0.44, 0.68)
        ax.set_title(GENERATORS[gen], fontsize=11, color=TEXT)
        ax.set_xlabel("Test AUC with 95% CI", color="#191919")
    handles = [plt.Line2D([], [], marker="o", color=TEXT_2, markerfacecolor="white", linewidth=2, markersize=7,
                          alpha=0.6, label="All E/H answer pairs (ordinary AUC)"),
               plt.Line2D([], [], marker="o", color=TEXT_2, linewidth=2, markersize=7,
                          label=f"Only pairs within {tolerance} characters of each other"),
               plt.Line2D([], [], color=TEXT_2, linewidth=1, label="Chance (AUC 0.5)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.90, bottom=0.30, wspace=0.08)
    return save(fig, "e8_length_matched_auc.png")


if __name__ == "__main__":
    for fig in (fig_methods, fig_by_task, fig_length_matched):
        print(fig().relative_to(REPO_ROOT))
