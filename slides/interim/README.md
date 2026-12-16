# Interim presentation (Dec 16, 2026; first planned for Dec 9): two versions

This folder holds **two versions** of the interim deck. Both are kept on purpose; do not delete or merge one into the other without both of us agreeing.

| Version | HTML (source, speaker notes in `<aside>`) | PDF | What it is |
|---|---|---|---|
| **Original** | `interim_deck.html` | `interim.pdf` | Ido's export of 2026-12-06 (artifact https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb), before the bot reviews below. Unchanged. |
| **Revised** | `interim_revised_deck.html` | `interim_revised.pdf` | Oren, 2026-12-08: the original plus the fixes from two more course reviewer-bot rounds. Ido, 2026-12-14: round 3 below (review fixes and the e8 checks). 16 slides, same design. Oren's 2026-12-08 version is commit `cd3bf76`. |

The revised HTML also works as a slideshow in a browser (added 2026-12-14): arrow keys, space or a click move between slides, F is full screen; open it from inside the repo so the figures load. Printing to PDF is unchanged.

We present the **revised** version (D-046). Edit the HTML, then re-print the PDF with headless Chrome:

```
chrome --headless=new --no-pdf-header-footer --virtual-time-budget=15000 --print-to-pdf=interim_revised.pdf interim_revised_deck.html
```

Keep every slide's content above the footer (about y 920 of 1080).

## What changed in the revised deck

Round 1 (bot verdict "Ready after minor revisions"):
- **Joint vs per-generator DictaBERT made explicit.** Slide 3: both were run, the per-generator models give the main results. Slides 10–11 = per-generator models; slides 12–13 = joint model. The 36% Nemotron error rate on slide 13 is the joint model (per-generator: 33%).
- **No claims of absence.** Cover, slides 7, 10, 11, 13, 14 say "not established" / "no reliable improvement detected" instead of "the signal is gone".
- **Translation confound** stated (slides 2, 4): H prompts are Claude translations, so H changes both language and translation provenance.
- 280 characters = requested limit, not enforced (slide 4). Use case reframed as a multilingual-evaluation diagnostic (slide 2).
- **New length-only baseline** (slide 9): logistic regression on character length, same split and bootstrap. Test AUC gpt-5-mini 0.501 [0.476, 0.528], Nemotron 0.598 [0.573, 0.623], joint 0.552 [0.533, 0.570]. The script is not in `src/` yet.
- ΔAUC CIs and per-criterion success breakdown (slide 10); hypotheses H1–H5 with current evidence (slide 14).
- Plan (slide 15): new core rows for an untouched confirmation set and a translation control; extra judges and Russian moved to "if time". Owners and dates are Oren's proposal, to confirm with Ido.

Round 2 (same verdict):
- Slide 12 title is observational ("Confident correct pairs: E is often the shorter answer"); answer lengths in characters shown; why the joint model is used.
- Slide 13: "four observed failure patterns", not "causes"; labelling was joint, not independent.
- Slide 15: confirmation-set freeze protocol; f/g/h codes point to `docs/ROADMAP.md`.
- Slide 5: Nguyen et al. 2026 described as the closest work and how it differs; novelty framed against the reviewed work.
- Smaller wording: "similar length" (slide 11, H3), "clear" instead of "strong" (cover), translation-check criterion (slide 3), named paired test (slide 7), DictaBERT rationale and Nemotron CI (slide 10), baseline settings fixed in advance (slide 9).

Round 3 (Ido with Claude, 2026-12-14; accepted by Ido and Oren the same day, D-045; the new error labels are still to be read by both). A review of the deck against the lecturer's midterm guide and the repo's metric files, then fixes. New numbers: `results/metrics/e8_checks.md`, `e8_error_groups.md`.
- **Slide order changed:** old slides 7 and 8 (two EDA slides) are merged into slide 7; baselines are slide 8, results slide 9; **new slide 10: results by task type** (the guide asks for per-group results; they were only in the notes). Slides 11–16 keep their numbers.
- **Slide 11, length check, new conclusion.** The earlier check kept only prompts whose own two answers have the same length (98 / 62 pairs) and found chance. A length-matched AUC across prompts (any E answer vs any H answer within 10 characters) uses every answer: Nemotron DictaBERT 0.615 → 0.566 [0.527, 0.601], artifacts-only 0.609 → 0.558, length-only 0.598 → 0.508; gpt-5-mini DictaBERT 0.548 → 0.544 [0.507, 0.582]. So length is part of Nemotron's signal, not all of it; what is left is still matched by surface features. Title, summary slide and H3 changed accordingly ("supported in a first check, to confirm").
- **Slides 12–13 now use the per-generator models** (they used the joint model). Slide 12: new gpt-5-mini example; in the 30 most confident correct pairs H is longer in 30 of 30 (Nemotron) and 12 of 30 (gpt-5-mini; it was 21 of 30 under the joint model). Slide 13: new 30-error sample, patterns 13 / 14 / 2 / 1, with an "effect on a user" column. **The labels are one pass and need review by both of us.**
- **Slide 8:** length-only now has a script; new nonlinear baseline (boosted trees on the 12 features: 0.514 / 0.558, worse than the linear model); the joint column moved to the notes. Slide 9: the results figure has both new rows; verdict per generator (+0.05 over artifacts is excluded for Nemotron, open for gpt-5-mini).
- **Slide 6:** length histogram instead of the counts chart; the prompts are translated English instructions, not native Hebrew queries. Slide 7: gpt-5-mini's open-QA length gap (−4.9 [−8.1, −1.7]).
- **Disclosures:** slide 3 says three smoke-tested models were dropped for large E/H length gaps (may understate detectability); slide 4 says LLM translation of the H prompt is the lecturer's spec; slide 5 adds output2prompt (Zhang et al. 2024), also on the references slide.
- **Slide 15, plan:** rows in priority order, internal task codes removed; the length question moves from Dec 30 to Dec 18; generating the new answers (Dec 20) is separated from scoring the confirmation set once after the freeze (Jan 2); Nemotron endpoint risk; paired length gap as the main outcome of the translation control; error analysis on train out-of-fold errors (Dec 29). DictaBERT tuning moved to Dec 20 (after the presentation); the noise floor moved to the "if time" row. Dates agreed on 2026-12-14 (D-045). No third generator: none of the smoke-tested models met our requirements (D-031).
- Cover: finding line reworded; date December 16, 2026.

Round 4 (Ido with Claude, 2026-12-14; **not yet read by Oren**, see `docs/OPEN_QUESTIONS.md`). A second review against the lecturer's guide (summary in `docs/PROGRESS.md`), then only the fixes that need no decision by us. No new experiments; no numbers changed except the two counts below.
- **Slide 3, "Planned" column corrected against the updated proposal deck** (`slides/proposal.pptx`, 2026-12-01). Data size was "225 prompts": 225 was the planned number of test prompts; the proposal planned 1,500 prompts, 9,000 answers and a 70/15/15 split. The row now says so, and its "Why" is one generator fewer, 10 prompts dropped, cross-validation on train instead of a fixed validation set. Generators: "3 commercial LLMs" → "3: gpt-5-mini, Gemini, one open-weight model". Translator: "Open Hebrew LLM (DictaLM 3.0)" → "One fixed LLM; first candidate DictaLM 3.0". The open note "check with Oren" in the speaker notes is replaced by what was checked.
- Slide 2: one sentence under Contribution: AUC measures how far the two conditions differ, it is not a tool for deciding on one answer.
- Slide 6: the test set is called exploratory (it was used for the Part 5 checks); the 13 dropped answers with no Hebrew are 4 E and 9 H (counted from `data/raw/generations/c2_main/`: gpt-5-mini 3 E / 7 H, Nemotron 1 E / 2 H).
- Slide 7: "about 12%" now reads "H about 12% longer" (train means: E 147.4, H 165.0; E is 10.7% shorter).
- Slide 8: "boosted trees (not tuned) do not improve on the linear model", instead of a conclusion drawn from them.
- Slides 9 and 14: "+0.05 excluded" is tied to this 1-seed run; the notes say the CIs cover test-prompt sampling only, not training variance. Slide 14, H3: the gpt-5-mini CI starts at 0.51.
- Slide 11: the history of the first length check is in the speaker notes only.
- Slide 13: the labels line says who labelled: a first pass by Claude, our joint review pending. Updated on 2026-12-16, round 5.
- Slide 16 notes: the related-work table was checked against the papers' full text; two cells are our reading, not the papers' words (Sun "English only", "10K per model").

Round 5 (Ido with Claude, 2026-12-16). Only the per-generator split on slide 13 changed.
- Slide numbers added to the footers of slides 2–16 (the text refers to slides by number).
- Slide 11: the bold "Still mostly length for Nemotron" contradicted the title ("part of the signal, not all of it") and the 0.57 left at matched length; it now reads "Length still drives Nemotron's pair ranking".
- Slide 13: Ido and Oren read the 30 error pairs together; 2 labels changed (E06, E23). Totals stay 13 / 14 / 2 / 1, the split is now 5 / 8 and 8 / 6 (was 4 / 9 and 9 / 5); the labels line and the notes say so.
- Slide 15: new core row for the zero-shot / few-shot LLM judge (Gemini, Oren, Dec 24; D-046), taken out of the "if time" row; the freeze row's wording was shortened to make room.
- Slide 14: the hypotheses were never written out, only named H1–H5 next to their status. The slide is now a table with each hypothesis as a full sentence, its evidence and its status; numbered 1–5 because H already means the Hebrew-prompt condition. It says which ones were not in the proposal. The Built / Found / Next columns are removed (the same content is on slides 6, 9–11 and 15).
- Slide 2: the block "Evaluation" is now "Main hypothesis and success rule", so the main hypothesis appears before the results. The success rule is unchanged.

Not done (for the final presentation): multiple seeds, the translation-control and confirmation-set experiments themselves, generation-parameter table, exclusions by condition.
