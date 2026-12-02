# Pilot summary (tasks b1 to b8, 2026-11-29 to 2026-12-02)

- Written: 2026-12-02 by Ido (with Claude), after the pilot was closed (D-034).
- Sources: every number below comes from the files listed in [Files](#files); the log of each step is in `docs/PROGRESS.md`, and the decisions are in `docs/DECISIONS.md`.
- Figures: `python -m src.evaluation.pilot_figures` (pull request 9) writes them to `visuals/result_figures/` from the saved metrics, so they match the tables.

## Bottom line
- **gpt-5-mini: no signal.** Every method, including a fine-tuned DictaBERT, is at chance (AUC 0.50 to 0.51, every 95% CI includes 0.5). Answers to Hebrew and English prompts have the same length (156 vs 153 characters, p = 0.5).
- **Nemotron 3.5 Super: a length signal only.** Answers to Hebrew prompts are longer (174 vs 150 characters, p < 1e-13; longer in 73% of prompts). The artifacts baseline (length and script ratios) reaches AUC 0.595 [0.565, 0.627]; text models do not beat it (TF-IDF 0.53, DictaBERT 0.557, which mostly tracks length).
- **The picture holds** without "ענה בעברית" in the Hebrew prompt (ablation H⁻) and with 500-character answers.
- **No method passes the success rule** of the proposal deck (AUC at least 0.60 with the CI above 0.5, and at least 0.05 above the artifacts baseline).
- **Decision (D-034):** go ahead with the full data in the main setup (1,500 prompts, D-035), which narrows the CIs from about ±0.04 to about ±0.015 and gives the BERT judge enough training data; add a length-controlled analysis. A well-supported "not detectable" is a valid result (`docs/PROJECT.md`, known risks).

## Setup

| Item | Pilot setting |
|---|---|
| Source prompts | 200 English prompts from no_robots and Dolly (b1 pool of 8,130; D-021), 67 open QA, 67 brainstorm, 66 short writing (D-029); flagged and time-sensitive prompts dropped. `data/processed/b3_prompts_en.jsonl` |
| Translation (condition H) | Claude `claude-opus-5-5` through Claude Code (D-026), fixed instruction with 3 examples (`configs/translation.yaml`); 200 of 200 ok; hand check 28 of 30 good (`results/metrics/b3_translation_review.md`) |
| Prompt wording (D-024) | E: `{English prompt} Keep the answer under 280 characters. Answer in Hebrew.` H: `{Hebrew prompt} שמור על התשובה מתחת ל-280 תווים. ענה בעברית.` |
| Generators (D-031, D-032) | `gpt-5-mini` (Azure, served `gpt-5-mini-2025-08-07`, `reasoning_effort: medium`) and Nemotron 3.5 Super (NVIDIA free endpoint, served `private/nvidia/nemotron-3.5-super-120b-a12b`); one answer per prompt, condition and generator |
| Answers | 800 in the main pilot (200 x 2 conditions x 2 generators), all ok on the first or a retried attempt |
| Label | 1 = E (English prompt + "Answer in Hebrew"), 0 = H (Hebrew prompt) |
| Methods | Artifacts baseline (length, word count, Latin, Hebrew and digit ratios, emoji, line breaks, markdown, lists, commas, final punctuation) + logistic regression; TF-IDF characters + LR; TF-IDF words + LR; DictaBERT (`dicta-il/dictabert`) fine-tuned, 3 epochs, lr 2e-5, max length 128 |
| Protocol | 5-fold CV grouped by prompt id (the two answers to one prompt are never split between train and test); AUC with a 2,000-sample bootstrap 95% CI over prompts; paired accuracy = share of prompts where the E answer gets the higher score; Wilcoxon signed-rank tests on paired features (`src/evaluation/pilot_analysis.py`, `src/training/bert_cv.py`) |

## Data quality (main pilot)

| Generator | Condition | No Hebrew | Over 280 chars | With Latin letters | Mean chars | Median chars |
|---|---|---|---|---|---|---|
| gpt-5-mini | H | 2 | 3 | 63 | 155.8 | 160 |
| gpt-5-mini | E | 1 | 2 | 54 | 153.3 | 158 |
| Nemotron | H | 0 | 4 | 39 | 173.7 | 169 |
| Nemotron | E | 0 | 1 | 31 | 150.0 | 146.5 |

Counts are out of 200 answers per row. A simple text search (Claude, 2026-12-02) found no answer that mentions the answer language (such as "Here is the answer in Hebrew"). It found 8 answers that open with "הנה ..." ("Here are ..."), 6 of them to Hebrew prompts; too few to matter on 200 prompts, but worth counting in the full data.

## Results

### Main pilot (280 characters, 200 prompts)

| Method | gpt-5-mini AUC [95% CI] | Nemotron AUC [95% CI] | Joint AUC [95% CI] |
|---|---|---|---|
| Artifacts + LR | 0.506 [0.474, 0.538] | **0.595 [0.565, 0.627]** | 0.554 [0.533, 0.576] |
| TF-IDF characters + LR | 0.509 [0.469, 0.550] | 0.534 [0.492, 0.574] | 0.540 [0.510, 0.571] |
| TF-IDF words + LR | 0.504 [0.461, 0.547] | 0.529 [0.486, 0.571] | 0.507 [0.476, 0.540] |
| DictaBERT, fine-tuned | 0.513 [0.489, 0.536] | 0.557 [0.526, 0.591] | 0.548 [0.526, 0.569] |

![AUC per method and generator](../visuals/result_figures/pilot_auc_by_method.png)

*Figure 1. ROC AUC with 95% bootstrap CI per method, main pilot. Solid line: chance; dashed line: the 0.60 success threshold. gpt-5-mini is at chance for every method; for Nemotron only the length-based baseline is clearly above chance, and no method reaches the threshold.*

![Paired length difference](../visuals/result_figures/pilot_length_difference.png)

*Figure 2. Per-prompt length difference (answer to the Hebrew prompt minus answer to the English prompt), main pilot. gpt-5-mini is centred on zero; Nemotron's answers to Hebrew prompts are longer by 24 characters on average.*

Paired differences (Wilcoxon): the only feature that differs for gpt-5-mini is the Hebrew-letter ratio (0.701 vs 0.712, p = 0.01; a small difference among 12 tests). For Nemotron, characters (p = 2.9e-14) and words (p = 1.4e-13) differ; no other feature does.

### Ablation H⁻: Hebrew prompt without "ענה בעברית" (200 prompts, both generators)
- gpt-5-mini: still at chance (all AUCs 0.49 to 0.51); 2 of 200 answers not in Hebrew.
- Nemotron: 46 of 200 answers to the H⁻ prompt were in English (22 of them brainstorm), which alone lifts the artifacts AUC to 0.666 [0.630, 0.703]. With these prompts dropped (`--hebrew-only`, 152 prompts) the result is back at the pilot level: artifacts 0.598 [0.564, 0.635], TF-IDF 0.50 to 0.51.
- Reading: the extra "ענה בעברית" in D-024 is needed for Nemotron, otherwise the answer language itself gives the label away. It does not hide a text signal for gpt-5-mini.

### Long answers: 500-character limit (D-033; 100 prompts, both generators)
- gpt-5-mini did not use the extra room (193 vs 182 characters; p = 0.03). AUC: artifacts 0.497, TF-IDF characters 0.558 [0.498, 0.620], TF-IDF words 0.544, DictaBERT 0.505 [0.465, 0.543].
- Nemotron: 275 vs 228 characters (p < 1e-7). AUC: artifacts 0.619 [0.574, 0.664], TF-IDF characters 0.569, DictaBERT 0.539 [0.496, 0.582].
- Reading: longer answers do not create a text signal beyond length. The lecturer suggests short answers, so 500 characters stays a reported variation only.

![AUC across pilot settings](../visuals/result_figures/pilot_auc_by_setting.png)

*Figure 3. Artifacts baseline and DictaBERT across the three pilot settings (DictaBERT was not run on the ablation). The ordering is stable: chance for gpt-5-mini, a length-sized signal for Nemotron.*

### By task type (main pilot)
- No task type stands out for gpt-5-mini (DictaBERT 0.49 to 0.53; TF-IDF characters on open QA 0.563 [0.496, 0.634], which touches 0.5).
- For Nemotron, DictaBERT is higher on brainstorm (0.598 [0.534, 0.663]) and open QA (0.575 [0.525, 0.631]) than on short writing (0.510). With 66 to 67 prompts per type and many comparisons, this is a lead to check on the full data, not a finding.

### Transfer between generators (main pilot)
All train-on-one, test-on-the-other AUCs are between 0.50 and 0.56. The highest, TF-IDF characters trained on Nemotron and tested on gpt-5-mini (0.555 [0.511, 0.602]), and TF-IDF words in the long pilot (0.59 [0.53, 0.67]), are not corrected for multiple comparisons and may be chance.

## What did not work (failed attempts)
- **Translator:** DictaLM 3.0 12B answered 3 of 10 trial prompts instead of translating them (first trial); after a new instruction, 3 of 10 still had serious problems. 24B could not run (no GPU; Kaggle required identity verification). Claude through Claude Code was adopted (D-026).
- **Gemini as a generator:** the AI Studio free tier allows 20 requests per day for `gemini-4-hydrogen`, and most calls returned 503; the pilot needed 400. Gemini stays the LLM judge only (D-030).
- **Second generator:** 20 free candidates were smoke-tested (D-031). Rejected for broken Hebrew (Qwen 3.8 27B, Granite 4.0 Micro, Laguna XS), large length gaps between the conditions (Mistral Small 3.1, Llama 3.3 70B, Nemotron 3 Ultra), errors or garbled words (Step 5, MiniMax M3.1), paid-only access (Mistral, DeepSeek, Grok, several Cloudflare models) or queues and 503s (GLM-5.3, Mistral Large 4, Kimi, Gemma 4).
- **Changing the setup did not create a signal:** removing "ענה בעברית" (H⁻) and allowing 500 characters both left the picture unchanged.
- **Engineering:** DictaBERT ran out of MPS memory on 500-character answers; `bert_cv.py` now frees memory between folds, and long answers use batch size 8.

## Limits
- 200 prompts (100 in the long pilot): CIs of about ±0.04; many comparisons (3 to 4 methods x 2 generators x 3 task types x transfer) without correction, so single values near 0.55 to 0.60 can be chance.
- One answer per prompt, condition and generator, so run-to-run variation of the generators is not measured.
- The H condition uses machine-translated prompts. Part of Nemotron's length gap may come from the translation (for example, Hebrew prompts that are longer or more explicit), not from the prompt language. Not checked yet.
- The pilot results shaped the next decisions (D-033, D-034), so the 200 pilot prompts are kept out of the final data (D-035).

## What the pilot changed, and what carries over to the full data
- Decisions: D-030 to D-035 (generators, pilot scope, long-answer pilot, scale-up, final prompt list).
- Full data (c1, c2): 1,500 new prompts, 500 per task type, same filters and wording, both generators (6,000 answers).
- To add in the analysis (d, f tasks): a length-controlled analysis (pairs of similar length, and length as a covariate), a check that Nemotron's length gap does not come from the translation, a correction for multiple comparisons, and an error analysis grouped by cause (required for the interim presentation).

## Files
| What | Where |
|---|---|
| Main pilot metrics | `results/metrics/b5_pilot.md`, `.json` |
| Ablation H⁻ (all prompts; Hebrew answers only) | `results/metrics/b5_ablation.md`, `b5_ablation_hebrew_only.md` |
| Long answers | `results/metrics/b5_long.md`, `b5_long_bert.md` |
| DictaBERT, main pilot | `results/metrics/b5_bert.md`; out-of-fold scores in `results/predictions/` |
| Answers | `data/raw/generations/b5_pilot/`, `b5_ablation/`, `b5_long/` |
| Inputs | `data/processed/b3_prompts_en.jsonl`, `b3_translations.jsonl`, `b5_long_inputs.jsonl` |
| Wording test (b2) and translation check (b3) | `results/metrics/b2_wording.md`, `results/metrics/b3_translation_review.md` |
| Figures | `visuals/result_figures/pilot_*.png` (pull request 9) |
