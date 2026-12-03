# e7: course reviewer bot on the interim deck, triaged

Ido with Claude, 2026-12-03. Not yet agreed with Oren.

**Status (2026-12-03):** Ido asked to apply the recommended items. Done: all of B, plus M2, M6, S5 and the slide-12 translation check from C (`results/metrics/e7_checks.md`, pull request 18). Not done: figure value labels (P1: the results figure already prints each AUC; values also in the notes), E/H wording audit beyond the edited slides (P4), D items. See `docs/PROGRESS.md`.

**Round 2 (2026-12-03):** second bot run (https://chatgpt.com/share/6b1178d7-ae28-83ed-b35e-5715d8440a2c). Applied: length-matched AUC for all models at 5/10/20 characters (all 0.48–0.53, none beats artifacts), near-duplicate sensitivity (AUC moves ≤ 0.006), and wording fixes (synthetic-data statement, baseline CIs, DictaBERT setup, split counts, paired accuracy is not AUC, cover finding, Nguyen et al.). Pull request 19.

- Source: the course "Midterm Report Reviewer Bot" (ChatGPT), run by Ido on the 13-slide PDF of the interim deck (artifact https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb). Shared chat: https://chatgpt.com/share/6b1173fe-4e24-83ed-824a-a5f988230b50
- Bot verdict: "Significant revision required", but "keep the overall structure, do not rebuild it". Strong: changes slide, dataset, EDA, baselines, honest negative result, error analysis, plan. Main concern: the results do not show a signal beyond length (Nemotron DictaBERT 0.615 vs artifacts 0.609, p 0.62), so the deck must say that plainly.
- The bot saw only the slides, not the repo or the speaker notes, and had no access to the course guides (it says its guide references are descriptive, not quotes). Many of its "missing" items are already in the repo. The lecturer's midterm guide stays the binding spec; the bot is a second opinion.
- Deadlines: e7 2026-12-08, presentation 2026-12-09.

## Buckets

- **A. Already done, only surface it** (slide line, speaker note or backup slide).
- **B. Slide wording or layout only**, no new numbers.
- **C. Small new analysis before 2026-12-09**, from files we already have (CPU, minutes to hours).
- **D. Final-phase work**: belongs in the completion plan, not in this deck.
- **E. Skip**: wrong, already covered, or not worth the slide space.

## Must fix (bot's top list)

| # | Bot point | Bucket | What we have / what to do |
|---|---|---|---|
| M1 | Make the negative result the headline (slide 10, "Critical") | B | Retitle slide 10, e.g. "DictaBERT does not beat surface features yet"; keep the 3 reading boxes. |
| M2 | Length-controlled experiment | C + D | Planned as f9. Before 12-09: paired accuracy of DictaBERT and artifacts-only on test pairs binned by \|length(E) − length(H)\| (near-equal pairs vs rest). Reporting only (D-041). Full length-matched test stays f9. |
| M3 | Explain the paired bootstrap and the prompt-level unit | A | Already "paired bootstrap over prompts" in `d3_baselines.md`, `d4_dictabert.md` and slide 9 notes. Add one line on slide 9 or 10: resample prompts, all 4 answers of a prompt move together, N resamples. |
| M4 | Task-level results | A | Tables exist in `d3_baselines.md` and `d4_dictabert.md` (short writing near 0.5, Nemotron brainstorm 0.670). Put a small per-task table on slide 10 or a backup slide. |
| M5 | Document DictaBERT and LR configurations | A | Both are in the notes of slides 9 and 10 (3 epochs, lr 2e-5, batch 16, max len 128, one seed; TF-IDF min_df 2, sublinear tf, C = 1). Move a one-line "Setup" to the slides or a backup slide. |
| M6 | Data-quality and leakage audit | A + C | d2 already has duplicates (no exact cross-prompt duplicates; near-duplicate prompt pairs across the split kept as a limitation, D-042). Add to slide 6 "Checks". New: one small table per generator × condition (empty, refusals, Latin text, over 280, identical H = E). |
| M7 | Translation confound | B | Slide 2: say the label is a prompt-construction condition: English instruction vs its LLM translation into Hebrew, same length limit and "answer in Hebrew" line (D-024). The related-work slide already calls this "our main risk". |
| M8 | Full references for slide 5 | B | All in `docs/RELATED_WORK.md` (titles, venues, URLs). Add a references line under the table or a backup slide. |

## Should improve

| # | Bot point | Bucket | What we have / what to do |
|---|---|---|---|
| S1 | Answer-length distributions | A | `visuals/result_figures/d1_length_hist.png` exists. Backup slide. |
| S2 | Duplicate and near-duplicate statistics | A | d2 (see M6). |
| S3 | Refusals and generation failures by condition | C | Part of the M6 table. 5,997 of 6,000 came back; 10 prompts dropped (2 missing, 8 non-Hebrew). |
| S4 | A representative difficult test example | E | Slide 11 already shows test pairs; slide 12 has error examples. |
| S5 | Error frequencies on the full test set | C | 228 of 596 test pairs are paired errors (120 gpt-5-mini, 108 Nemotron), in slide 12 notes. Add to the slide, plus error rate per generator × task type (small heatmap). Labelling all 228 by cause is manual: D. |
| S6 | Explain how the joint classifier is evaluated | B | Notes of slides 3 and 10 say it: one joint model, scored on each generator's test subset (D-028). One line on slide 10. |
| S7 | Feedback-to-change mapping | B | Slide 3, row "Direction": the change came from the lecturer's feedback on the v1 proposal (2026-11-11). Say so. |
| S8 | Generation prompts and settings | A | `data/README.md` (pinned model versions, default sampling, no system prompt, `configs/generation.yaml`, `configs/prompt_template.yaml`), slide 4 notes. One line or backup slide. |

## Final polish

| # | Bot point | Bucket | What to do |
|---|---|---|---|
| P1 | Readability of numbers on slides 8–10 | B | Value labels on the results figure, or a small table beside it. |
| P2 | Slide 5 title overclaims novelty | B | e.g. "No prior work detects the prompt language from one answer" → "An open gap: prompt language from a single answer". |
| P3 | Concise conclusion slide | B | One slide: what works, what does not, what we test next. Fits the guide (Part 5 → 6 bridge). |
| P4 | Standardise E/H terms | B | Check every slide says E and H the same way. |
| P5 | References slide or appendix | B | Same as M8. |
| P6 | Repository deliverables explicit | B | Plan slide, last row: data card, env, scripts, checkpoints, rerun instructions. |

## Slide-by-slide points not in the lists above

| Slide | Bot point | Bucket | Note |
|---|---|---|---|
| 1 | One-sentence hypothesis | B | Optional; the cover question already states it. |
| 2 | Example is from train, add a test one | E | Slide 11 has test pairs. |
| 2 | Say the detector cannot show intent or authorship | B | One line; also a likely question (Q15). |
| 3 | How the 20 free models were smoke-tested | A | Answer in rehearsal; repo has it (D-031). |
| 3 | How the 30 translations were chosen | A | 10 per task type, drawn before translation, reviewer blind to flags (`c1_translation_review.md`). Notes line. |
| 4 | Filtering criterion is subjective | A | Flags are rule-based (`prompt_sources.py`: English-only form, embedded text to translate, reasoning). Counts in PROGRESS (414 / 66 / 31 flagged). Notes. |
| 4 | Examples of rejected records | E | 8 non-Hebrew answers exist; not worth slide space now. |
| 6 | Licenses and versions | A | Slide 6 has licenses; dataset revisions in `prompt_sources_meta.json`. |
| 6 | "No shared text" too vague | A | d2: exact and near-duplicate check (M6). |
| 7 | How characters are counted | B | Notes: Unicode characters of the answer as returned (check the code before saying more). |
| 7 | Show distributions, not only means | A | S1. |
| 8 | Multiple comparisons | A | Notes of slide 10 already mention Bonferroni; add "exploratory" to slide 8's caption. |
| 9 | CV mean ± SD | A | Train CV AUC with CI is in `d3_baselines.md`. |
| 11 | Selected pairs are not representative | B | Label "illustrative, picked among the most confident". |
| 11 | Decision threshold | A | We use AUC and paired accuracy (no threshold). Say so if asked. |
| 12 | Causes not mutually exclusive; labelling rules | A | "One main cause per error", agreed by Ido and Oren (D-041). Inter-annotator check: D. |
| 12 | Performance with / without Latin-text prompts | C | AUC on test without the prompts flagged `latin_text`. Cheap. |
| 13 | Prioritise the scientific core | B | Reorder: f9 (length) and f7 (stats) first; extra judges and variations (Russian, placement) marked optional. |
| 13 | Cross-generator transfer with 2 generators | B | Two directions: train gpt-5-mini → test Nemotron, and back. Say so. |

## What we do not take

- The bot's AUC chart (section 7) has wrong numbers (all 0.5 / 0.6); ignore it.
- "Clarify Jan 13 vs Jan 27": the plan's last row already gives both.
- Expanding translation validation, double annotation and semantic-equivalence checks before 12-09: no time; they go to D (final phase) if we keep them.

## Likely questions (for the timed rehearsal)

Short answers from our own files. Say each in under 30 seconds.

1. **What exactly do you detect?** The prompt condition: English instruction + "Answer in Hebrew" vs the same instruction translated to Hebrew. The judge sees only the Hebrew answer. Not intent, not authorship.
2. **Why did you drop impostor detection?** Lecturer feedback: intent is not in the text, labels would be guesses; prompt language is known by construction.
3. **Are E and H prompts equivalent?** Same source, Claude translation with one fixed instruction, 30 of 30 hand-checked (blind, drawn before translation), automatic flags on all 1,500, prompts that translation would change were dropped. Remaining risk: translationese, our main risk (Valentini).
4. **Why Claude as translator?** DictaLM 12B answered 3 of 10 trial prompts instead of translating. Claude is never a generator or a judge.
5. **Why only two generators?** Student access: Azure gave gpt-5-mini; of 20 free models only Nemotron wrote good Hebrew. Limits generalisation; we say so.
6. **Why is Nemotron easier?** It writes ~18 characters longer answers to Hebrew prompts; the judge reads that.
7. **Does DictaBERT beat the artifacts baseline?** No. Nemotron +0.006 (p 0.62), gpt-5-mini +0.014 (p 0.48).
8. **Leakage?** Split by prompt id; all 4 answers of a prompt on one side; no exact duplicates across prompts; 19 near-duplicate prompt pairs cross the split, reported as a limitation (D-042).
9. **Why AUC?** Threshold-free, labels balanced by design; we also report paired accuracy.
10. **How are CIs computed?** Paired bootstrap over prompts, all answers of a prompt resampled together.
11. **What if you control for length?** First check (e7): on pairs within 10 characters, DictaBERT is at chance for both generators (0.51 and 0.45). f9 makes it final.
12. **Most important error type?** Length or format inversion (13 of 30), then near-identical pairs (10 of 30): the floor of the task.
13. **What do you contribute if it does not work?** A paired Hebrew dataset, the protocol, per-generator detectability with CIs, and evidence of when the signal is only length.
14. **Unseen generator?** Not shown yet; cross-generator transfer is f5.
15. **Influence operations?** Not directly: a statistical signal under controlled conditions, not authorship or intent.

## Open for Ido and Oren

- Which buckets to do before 12-09 (suggested: all of B and M2, M6 and S5 from C).
- Oren's share of e7 (timed rehearsal together).
- Institution on the cover: Ido confirmed "Bar-Ilan University" is correct (2026-12-03).
- Plan dates: f9 (length-matched test) is due 2026-12-30; the bot advises doing it first. Move it earlier? Needs Oren.
