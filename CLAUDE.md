# Instructions for Claude (shared by both team members)

This project (repo: `cross-lingual-prompt-detection`) is worked on by two people, **Ido** and **Oren**, each with their own Claude.
Chat history is NOT shared and NOT a source of truth. **This repository is the single source of truth.**

## At the start of every session
1. `git pull` (or re-clone) to get the latest state.
2. Read, in order: `docs/PROJECT.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`, `docs/OPEN_QUESTIONS.md`, `docs/ROADMAP.md`.
3. Treat anything not written in these files as unknown. Do not rely on memory of past chats.

## During and at the end of every session
Every decision and every piece of progress must be recorded in the repo before the session ends:
- **New or changed decision** → append an entry to `docs/DECISIONS.md` (never delete old entries; mark them `Superseded by D-XXX`).
- **Work done** (code, data, research, slides, experiments) → add a dated entry at the top of `docs/PROGRESS.md`.
- **Open question / something waiting on the other person** → add to `docs/OPEN_QUESTIONS.md`; move it to `Resolved` with a pointer to the decision when answered.
- **Change to scope, task definition or methods** → update `docs/PROJECT.md` as well.
- **Task finished, added or reassigned** → the shared roadmap board is where tasks are checked off; `docs/ROADMAP.md` mirrors it (status synced by a scheduled task). The lecturer's requirements in `docs/ROADMAP.md` are binding: before any milestone, check that every requirement for it is covered.
- Every entry says **who** (Ido / Oren) and the **date** (YYYY-MM-DD).

If a decision was discussed but not agreed by both, log it as an open question, not a decision.

## Git workflow
- Documentation updates (`docs/`, `CLAUDE.md`, `README.md`): commit directly to `main`.
- Code and experiments: work on a branch named `<name>/<topic>` (e.g. `oren/baseline-tfidf`) and open a PR; document it in `PROGRESS.md` anyway.
- Always `git pull --rebase` before pushing. On conflicts in docs files, keep both sides' entries.
- Commit messages in English, prefixed with the author: `[Ido] ...` / `[Oren] ...`.

## Language
- Everything in the repo (code, comments, docs, commit messages): **English only**.
- Chat with the user: Hebrew is fine.

## Repo layout
- `docs/` — project documentation (see above).
- `slides/` — one current deck per milestone, as PDF and PPTX, nothing else: `proposal.*`, `interim.*`. Keep drafts out of `main`; older versions are in git history.
  - `interim.html` is the source of the interim deck (figures embedded, speaker notes in `<aside>`, arrow keys to navigate). After an edit, re-print the PDF and update the PPTX to match:
    `chrome --headless=new --no-pdf-header-footer --virtual-time-budget=15000 --print-to-pdf=slides/interim.pdf slides/interim.html`
- Files removed on 2026-12-16 (v1 archive, deck drafts, one-off run instructions) are at commit `e122d3f`; older log entries still mention them. Example: `git show e122d3f:docs/E7_BOT_REVIEW.md`.
- Code and experiment layout (D-020, from the lecturer's GitHub submission guide):
  - `src/` — code: `data/`, `models/`, `training/`, `evaluation/`, `utils/` (e.g. `utils/check_api_keys.py`).
  - `notebooks/` — numbered notebooks (`01_data_exploration.ipynb`, ...).
  - `data/` — `raw/`, `processed/`, `samples/`.
  - `configs/` — experiment and generation configs.
  - `results/` — `metrics/`, `predictions/`, `experiment_logs/`.
  - `visuals/` — `visual_abstract.png`, `pipeline.png`, `result_figures/`.
  - `tests/` — tests (incl. secret guards).
  - Root: `requirements.txt`, `environment.yml`, `.env.example`, `LICENSE` (MIT for code; data licenses per source, D-039).
- Secrets: API keys live only in a local `.env` (git-ignored). Never commit, print or paste keys. Setup: `docs/SETUP.md`.
