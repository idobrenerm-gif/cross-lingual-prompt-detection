# Interim presentation (Dec 9, 2026): two versions

This folder holds **two versions** of the interim deck. Both are kept on purpose; do not delete or merge one into the other without both of us agreeing.

| Version | HTML (source, speaker notes in `<aside>`) | PDF | What it is |
|---|---|---|---|
| **Original** | `interim_deck.html` | `interim.pdf` | Ido's export of 2026-12-06 (artifact https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb), before the bot reviews below. Unchanged. |
| **Revised** | `interim_revised_deck.html` | `interim_revised.pdf` | Oren, 2026-12-08: the original plus the fixes from two more course reviewer-bot rounds. Same 16 slides, same design. |

Which one to present is an open question (see `docs/OPEN_QUESTIONS.md`). Edit the HTML, then re-print the PDF with headless Chrome:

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

Not done (for the final presentation): nonlinear length baseline, multiple seeds, the translation-control and confirmation-set experiments themselves, generation-parameter table, exclusions by condition.
