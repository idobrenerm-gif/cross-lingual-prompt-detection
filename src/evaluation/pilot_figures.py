"""Figures for the pilot summary (docs/PILOT_SUMMARY.md).

Usage (from the repo root):
    python -m src.evaluation.pilot_figures

Reads the saved pilot results (results/metrics/b5_*.json) and the pilot answers
(data/raw/generations/b5_pilot/), and writes three PNG figures to
visuals/result_figures/. Nothing is recomputed: every AUC and CI comes from the
metrics files, so the figures always match the tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS = REPO_ROOT / "results" / "metrics"
OUT = REPO_ROOT / "visuals" / "result_figures"

GENERATORS = {"gpt-5-mini": "gpt-5-mini", "nemotron": "Nemotron 3.5 Super"}
# Reference categorical palette, slots 1-2 (blue, orange), light mode.
COLORS = {"gpt-5-mini": "#257de0", "nemotron": "#f47230"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
SUCCESS_AUC = 0.60  # success rule of the proposal deck

METHODS = [  # (label, file, key); key None = BERT results file
    ("Artifacts (length, script ratios) + LR", "b5_pilot", "artifacts_lr"),
    ("TF-IDF characters + LR", "b5_pilot", "tfidf_char_lr"),
    ("TF-IDF words + LR", "b5_pilot", "tfidf_word_lr"),
    ("DictaBERT, fine-tuned", "b5_bert", None),
]
SETTINGS = [  # (label, analysis file, BERT file or None)
    ("Main pilot\n280 chars, 200 prompts", "b5_pilot", "b5_bert"),
    ("Ablation H⁻\nHebrew answers only", "b5_ablation_hebrew_only", None),
    ("Long answers\n500 chars, 100 prompts", "b5_long", "b5_long_bert"),
]


def load(name: str) -> dict:
    return json.loads((METRICS / f"{name}.json").read_text(encoding="utf-8"))


def result(name: str, generator: str, key: str | None) -> dict:
    data = load(name)
    if key is None:
        return data["results"][generator]
    return data["generators"][generator]["classifiers"][key]


def style(ax: plt.Axes) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def reference_lines(ax: plt.Axes) -> None:
    ax.axvline(0.5, color=TEXT_2, linewidth=1)
    ax.axvline(SUCCESS_AUC, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))


def dot_rows(ax: plt.Axes, rows: list[tuple[str, dict[str, dict]]]) -> None:
    """One row per label; one dot with a 95% CI per generator."""
    offsets = {"gpt-5-mini": -0.14, "nemotron": 0.14}
    for i, (_, per_gen) in enumerate(rows):
        for gen, r in per_gen.items():
            y = i + offsets[gen]
            lo, hi = r["ci95"]
            ax.plot([lo, hi], [y, y], color=COLORS[gen], linewidth=2, solid_capstyle="round")
            ax.plot(r["auc"], y, "o", color=COLORS[gen], markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{r['auc']:.2f}", (hi, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"})
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0.40, 0.72)


def legend(fig: plt.Figure) -> None:
    handles = [plt.Line2D([], [], marker="o", color=COLORS[g], linewidth=2, markersize=7,
                          label=GENERATORS[g]) for g in GENERATORS]
    handles += [
        plt.Line2D([], [], color=TEXT_2, linewidth=1, label="Chance (AUC 0.5)"),
        plt.Line2D([], [], color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)),
                   label=f"Success threshold (AUC {SUCCESS_AUC:.2f})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9,
               labelcolor=TEXT)


def fig_methods() -> Path:
    rows = [(label, {g: result(f, g, k) for g in GENERATORS}) for label, f, k in METHODS]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    style(ax)
    reference_lines(ax)
    dot_rows(ax, rows)
    ax.set_xlabel("ROC AUC, 5-fold CV grouped by prompt (95% bootstrap CI over prompts)",
                  color=TEXT_2)
    ax.set_title("Main pilot: no method finds the prompt language in gpt-5-mini answers;\n"
                 "for Nemotron only the length-based baseline clears 0.5",
                 loc="left", fontsize=11, color=TEXT)
    legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save(fig, "pilot_auc_by_method.png")


def fig_settings() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (method, key) in zip(axes, [("Artifacts + LR", "artifacts_lr"), ("DictaBERT", None)]):
        style(ax)
        reference_lines(ax)
        rows = []
        for label, analysis, bert in SETTINGS:
            name = analysis if key else bert
            if name is None:
                rows.append((label, {}))
                continue
            rows.append((label, {g: result(name, g, key) for g in GENERATORS}))
        dot_rows(ax, rows)
        for i, (_, per_gen) in enumerate(rows):
            if not per_gen:
                ax.text(0.41, i, "not run", va="center", fontsize=9, color=TEXT_2)
        ax.set_title(method, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("ROC AUC (95% CI)", color=TEXT_2)
    fig.suptitle("Across pilot settings the picture holds: chance for gpt-5-mini, "
                 "a length signal for Nemotron", x=0.01, ha="left", fontsize=11, color=TEXT)
    legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    return save(fig, "pilot_auc_by_setting.png")


def paired_length_diffs(generator: str) -> np.ndarray:
    """Per prompt: characters of the Hebrew-prompt answer minus the English-prompt answer.

    Same rule as pilot_analysis: last record per sample, ok status, both conditions."""
    path = REPO_ROOT / "data" / "raw" / "generations" / "b5_pilot" / f"{generator}.jsonl"
    last: dict[tuple[str, str], dict] = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        last[(r["prompt_id"], r["condition"])] = r
    chars: dict[str, dict[str, int]] = {}
    for (pid, cond), r in last.items():
        if r["status"] == "ok" and cond in ("he_prompt", "en_suffix"):
            chars.setdefault(pid, {})[cond] = len(r["response"])
    return np.array([c["he_prompt"] - c["en_suffix"] for c in chars.values() if len(c) == 2])


def fig_length() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    bins = np.arange(-200, 201, 20)
    for ax, gen in zip(axes, GENERATORS):
        d = paired_length_diffs(gen)
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        ax.hist(np.clip(d, -199, 199), bins=bins, color=COLORS[gen], edgecolor="white",
                linewidth=2)
        ax.axvline(0, color=TEXT_2, linewidth=1)
        ax.axvline(d.mean(), color=TEXT, linewidth=1.5, linestyle=(0, (4, 3)))
        share = (d > 0).mean()
        ax.set_title(f"{GENERATORS[gen]}\nmean {d.mean():+.0f} chars; H answer longer "
                     f"in {share:.0%} of {len(d)} prompts",
                     loc="left", fontsize=10, color=TEXT)
    axes[0].set_ylabel("Prompts", color=TEXT_2)
    fig.supxlabel("Hebrew-prompt answer minus English-prompt answer (characters)",
                  color=TEXT_2, fontsize=10)
    fig.suptitle("Answer length, paired by prompt (main pilot). Dashed line = mean; "
                 "values beyond ±200 fall in the edge bins",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, "pilot_length_difference.png")


def save(fig: plt.Figure, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    for path in (fig_methods(), fig_settings(), fig_length()):
        print(path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
