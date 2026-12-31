# Dataset card: Hebrew answers to Hebrew vs. cross-lingual prompts

Written by Oren on 2026-12-03 (task c4). All numbers below were computed from the files in this folder on 2026-12-03; the file each table comes from is named under it.

## Summary

Each example is a short Hebrew answer written by an LLM. The label says which prompt produced it:

| Label | Condition | Prompt sent to the model |
|---|---|---|
| `he_prompt` | Hebrew prompt (H) | `{Hebrew translation} שמור על התשובה מתחת ל-280 תווים. ענה בעברית.` |
| `en_suffix` | Cross-lingual prompt (E) | `{English prompt} Keep the answer under 280 characters. Answer in Hebrew.` |

The design is paired. Every source prompt is answered in both conditions by both generators, so each prompt has exactly four answers. The labels are known by construction, and the two classes are balanced in every split, generator and task type.

| | Prompts | Answers |
|---|---|---|
| Train | 1,192 | 4,768 |
| Test | 298 | 1,192 |
| **Total** | **1,490** | **5,960** |

Main files: `data/processed/c3/train.jsonl`, `data/processed/c3/test.jsonl`, `data/processed/c3/summary.json`.

## Sources and licenses

Source prompts (English) come from two public instruction datasets on the Hugging Face Hub. The revision used is pinned in `results/metrics/prompt_sources_meta.json`.

| Source | Hugging Face id | Revision | License | Used categories |
|---|---|---|---|---|
| Dolly | `databricks/databricks-dolly-15k` | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | CC BY-SA 3.0 | open_qa, general_qa, brainstorming, creative_writing |
| No Robots | `HuggingFaceH4/no_robots` | `e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b` | CC BY-NC 4.0 | Open QA, Brainstorm, Generation |

- Both licenses require attribution. CC BY-SA 3.0 (Dolly) requires that adapted material is shared under the same license (or a later version of it). CC BY-NC 4.0 (No Robots) forbids commercial use.

### License of this dataset (D-039)

No single license meets both source licenses, so each record keeps the license of its source prompt, given by its `source` field:

| `source` | Records | License of the record (prompt, translation and answers) |
|---|---|---|
| `dolly` | 3,840 answers (960 prompts) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `no_robots` | 2,120 answers (530 prompts) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

When you use the data, credit the source dataset (see Citation) and this project. If you need data for commercial use, keep only `source: dolly` records.

**Model output terms (notice).** The generated answers are also subject to the terms of the generator services, which our license cannot lift: `gpt-5-mini` through Azure OpenAI, and Nemotron 3.5 Super through NVIDIA's free trial endpoint (build.nvidia.com), whose terms allow evaluation use only (D-031).

The code in this repository is under the MIT License (`LICENSE`).

## How the data was built

| Step | Task | What happened | Main record |
|---|---|---|---|
| 1. Candidate pool | b1 | Kept single-turn prompts in the categories above, with no attached passage. Prompt at most 300 characters; human reference answer at most 500 characters (a proxy for "short answer"); exact duplicates removed. 25,011 rows → 8,130 candidates. Prompts were flagged when translation would change the task (English-only form such as rhymes or acrostics, embedded text to translate, reasoning). | `src/data/prompt_sources.py`, `results/metrics/prompt_sources_counts.md`, D-021 |
| 2. Final prompt list | c1 | Dropped all flagged prompts and prompts that match a time-word filter ("current", "today", ...), and excluded the 200 pilot prompts. Sampled 500 prompts per task type (seed 20261202), 1,500 in total. | `src/data/translation_sample.py`, `results/metrics/c1_sample_counts.json`, D-035 |
| 3. Translation | c1 | Each English prompt was translated into Hebrew by Claude (`claude-opus-5-5`, effort medium) through Claude Code, with a fixed translation instruction (masculine singular address). Claude is not a generator or a judge (D-026). 1,500 of 1,500 ok; 2 broken outputs were re-translated with the same settings. | `configs/translation.yaml`, `data/processed/c1_translations.jsonl` |
| 4. Generation | c2 | Each prompt was sent in both conditions to both generators: one answer per (prompt, condition, generator), a single user message with no system prompt, each model's default sampling pinned in the config. 5,997 of 6,000 answers ok. | `src/data/generate.py`, `configs/generation.yaml`, `configs/prompt_template.yaml`, `data/raw/generations/c2_main/` |
| 5. Cleaning and split | c3 | Dropped 10 prompts with all four of their answers (see below). Split by prompt id: 20% test, stratified by task type (seed 20261203); 5 grouped folds on train for model selection. | `src/data/clean_split.py`, `data/processed/c3/`, D-036 to D-038 |

### Generators

| Generator | Model version served (pinned) | Provider | Sampling | Settings hash |
|---|---|---|---|---|
| `gpt-5-mini` | `gpt-5-mini-2025-08-07` | Azure OpenAI | `reasoning_effort: medium`, `max_completion_tokens: 8000` | `5718bb7cd46175a1` |
| `nemotron` | `private/nvidia/nemotron-3.5-super-120b-a12b` (requested as `nvidia/nemotron-3.5-super-vl-120b-a12b`) | NVIDIA build.nvidia.com, free trial | default, `max_tokens: 4096` | `59f16a4365063205` |

All 5,960 kept answers have one settings hash per generator and the expected model version, and all ended with `finish_reason: stop`.

### What was dropped in cleaning

| Reason | Prompts | Rule |
|---|---|---|
| No Nemotron answer after all retries (`dolly-1070`, `no_robots-f93c47…`; both ask for lists that cannot fit in 280 characters) | 2 | D-036 |
| At least one answer with no Hebrew letters (13 flagged answers in 8 prompts; e.g. emoji-only answers to an emoji-story prompt) | 8 | D-037 |
| **Total** | **10** | |

The whole prompt is dropped (all four answers), so every kept prompt still has a complete pair in each generator. Answers over 280 characters are kept (D-037). The list of dropped ids is in `data/processed/c3/summary.json`.

## Sizes

### Prompts per task type, source and split

| Task type | Source | Train | Test | Total |
|---|---|---|---|---|
| open QA | Dolly | 329 | 78 | 407 |
| | No Robots | 70 | 22 | 92 |
| brainstorm | Dolly | 354 | 95 | 449 |
| | No Robots | 42 | 4 | 46 |
| short writing | Dolly | 91 | 13 | 104 |
| | No Robots | 306 | 86 | 392 |
| **Total** | | **1,192** | **298** | **1,490** |

Per task type: open QA 499 (train 399, test 100), brainstorm 495 (396, 99), short writing 496 (397, 99). The split is stratified by task type, not by source.

### Answers per split, generator and label

| Split | Generator | `he_prompt` | `en_suffix` | Total |
|---|---|---|---|---|
| Train | `gpt-5-mini` | 1,192 | 1,192 | 2,384 |
| Train | `nemotron` | 1,192 | 1,192 | 2,384 |
| Test | `gpt-5-mini` | 298 | 298 | 596 |
| Test | `nemotron` | 298 | 298 | 596 |
| **Total** | | **2,980** | **2,980** | **5,960** |

Train folds (`fold` field, grouped by prompt id): 240, 239, 238, 238 and 237 prompts.

### Answer length (characters)

| Generator | Label | Mean | Median | Max | Over 280 |
|---|---|---|---|---|---|
| `gpt-5-mini` | `he_prompt` | 150.2 | 155 | 314 | 9 |
| `gpt-5-mini` | `en_suffix` | 150.4 | 157 | 556 | 14 |
| `nemotron` | `he_prompt` | 165.2 | 165 | 375 | 21 |
| `nemotron` | `en_suffix` | 147.3 | 151 | 548 | 11 |

Mean length by task type (`he_prompt` vs `en_suffix`): `gpt-5-mini` open QA 142.5 vs 137.8, brainstorm 152.5 vs 155.0, short writing 155.6 vs 158.5; Nemotron 151.0 vs 130.2, 170.2 vs 150.2, 174.5 vs 161.7. Nemotron's answers to Hebrew prompts are longer, as in the pilot. This is a known non-textual cue, measured by the artifacts-only baseline.

## Record format

One JSON object per line in `train.jsonl` and `test.jsonl`:

| Field | Meaning |
|---|---|
| `sample_id` | `{prompt_id}__{condition}__{generator}__r0` |
| `prompt_id` | Source prompt id (`dolly-<n>` or `no_robots-<hash>`); the grouping key for splits and folds |
| `source` | `dolly` or `no_robots` |
| `task_type` | `open_qa`, `brainstorm` or `short_writing` |
| `condition`, `label` | `he_prompt` or `en_suffix` (same value in both fields) |
| `generator` | `gpt-5-mini` or `nemotron` |
| `returned_model` | Model version reported by the API |
| `settings_hash` | Hash of the generation settings and prompt wording |
| `prompt_text` | The full prompt sent to the generator |
| `response` | The generated Hebrew answer (the classifier input) |
| `finish_reason` | Always `stop` in the kept data |
| `checks` | Automatic checks: `chars`, `hebrew_letters`, `latin_letters`, `no_hebrew`, `over_280`, `emoji`, `line_breaks` |
| `split` | `train` or `test` |
| `fold` | 0 to 4 for train, `null` for test |

The raw files in `data/raw/generations/c2_main/` keep every attempt, including failed ones (rate limits, empty answers), so they have more lines than samples.

## Quality checks

- **Translations (c1).** Oren checked 30 translations by hand (10 per task type, drawn before translation): 30 of 30 good. He saw only the English and the Hebrew, without automatic flags or Claude's notes (`data/samples/c1_review_check_1.csv`, `results/metrics/c1_translation_review.md`). Automatic flags were computed for all 1,500 (e.g. `latin_text` 172, `question_mark_changed` 51, `missing_number` 48, `mostly_latin` 14, `too_long` 2). All 18 prompts flagged `too_long`, `added_line_breaks` or `mostly_latin` were read; 2 broken ones were translated again. The same process on the 200 pilot prompts gave 28 of 30 good (`results/metrics/b3_translation_review.md`).
- **Generation (c2).** Every answer is checked automatically (the `checks` field). The run stops if the API reports a different model version than the pinned one, and failed attempts (API error, empty answer, non-`stop` finish) are retried and logged. Claude reviewed the run logs and flags (`docs/PROGRESS.md`, 2026-12-03).
- **Cleaning (c3).** Missing and no-Hebrew answers were removed with their whole prompt (above). `tests/test_clean_split.py` checks that a bad answer drops its whole prompt and that the split is stratified and reproducible. On the final files (checked on 2026-12-03): no prompt appears in both train and test, every prompt has exactly four answers, and none of the 200 pilot prompts is included.
- **Leakage.** Splits and folds are by prompt id, so the two answers to the same source prompt are never on different sides. The 200 pilot prompts are not in this dataset (D-035). No answer text is repeated across prompts; paraphrased source prompts can still fall on both sides (see Limitations, D-042).

## Pilot development set (not part of the main dataset)

Before the full run, a pilot of 200 other prompts (67 open QA, 67 brainstorm, 66 short writing; task b3) was used to choose the setup. It is kept apart as a development set, because its results shaped our decisions (D-033, D-034, D-035):

| Run | Prompts | Answers | Files |
|---|---|---|---|
| Main pilot (280 characters) | 200 | 800 | `data/raw/generations/b5_pilot/` |
| Ablation H⁻ (Hebrew prompt without "ענה בעברית") | 200 | 400 (Hebrew condition only) | `data/raw/generations/b5_ablation/` |
| Long answers (500 characters) | 100 | 400 | `data/raw/generations/b5_long/` |

Inputs: `data/processed/b5_pilot_inputs.jsonl`, `data/processed/b5_long_inputs.jsonl`. Results and lessons: `docs/PILOT_SUMMARY.md`.

**Confirmation set (f14), not part of the dataset above.** 600 new prompts, 2,397 of 2,400 answers ok (3 Nemotron answers missing), raw and not cleaned: `data/raw/generations/f14_confirm/`, inputs `data/processed/f14_inputs.jsonl`. Do not read or train on these answers before the detectors are frozen (D-051).

**Translation control (f19), proposed.** `data/processed/f19_prompts_en.jsonl`: 200 c3 train prompts to translate again with another model. No translations or answers yet; rules in `docs/F19_TRANSLATION_CONTROL.md`.

**Placement variation (f6), not part of the dataset above.** The 298 test prompts answered again with the language instruction before the prompt: 1,192 of 1,192 answers ok, raw and not cleaned, `data/raw/generations/f6_start/`, inputs `data/processed/f6_inputs.jsonl`, wording `configs/prompt_template_start.yaml`. For evaluation only: do not train or choose settings on these answers.

## Limitations

- **Generated answers were not checked by hand.** Only automatic checks were run on them. The hand check covers the translations only.
- **Translationese.** The Hebrew prompts are machine translations (by Claude), not prompts written by Hebrew speakers. A detector may pick up the effect of a translated prompt rather than of the prompt language.
- **Length cue.** Nemotron writes longer answers to Hebrew prompts (about 18 characters on average). A classifier can use length alone, so results must be compared with the artifacts-only baseline.
- **Source imbalance inside task types.** Brainstorm and open QA come mostly from Dolly, short writing mostly from No Robots, so task type and source are partly confounded.
- **One answer per cell.** Each (prompt, condition, generator) has a single sampled answer, so sampling noise is not measured.
- **Two generators only** (D-031). The NVIDIA trial endpoint may be retired, so the Nemotron answers cannot always be regenerated; the raw records are kept.
- **Language.** English is the only source language. A Russian variation is planned if time allows (D-034).
- **Paraphrased prompts across the split** (D-042). Dolly contains some questions twice in different words (e.g. "What's the difference between tennis and pickleball?" three times). In 19 such pairs one prompt is in train and the other in test (15 of 298 test prompts; found in d2 as answer pairs with embedding cosine >= 0.95, `notebooks/01_data_exploration.ipynb`, section 9). Both answers of a prompt are on the same side, so this is topic overlap, not label leakage; the split was kept.
- **Test size.** 596 test answers per generator give a 95% interval of about ±0.04 on accuracy or AUC (D-038).

## Reproduce

```
python -m src.data.prompt_sources                 # b1: candidate pool
python -m src.data.translation_sample --stage c1  # c1: sample 1,500 prompts
python -m src.data.clean_split                    # c3: clean and split (seed 20261203)
```

Translation and generation need API access or a Claude plan, and their outputs differ between runs, so the committed files are the reference copy. Setup: `docs/SETUP.md`.

## Citation

If you use this data, credit the source datasets:

- Conover, M. et al. (2023). *Free Dolly: Introducing the World's First Truly Open Instruction-Tuned LLM*. Databricks. Dataset `databricks/databricks-dolly-15k`, CC BY-SA 3.0.
- Rajani, N. et al. (2023). *No Robots*. Hugging Face H4. Dataset `HuggingFaceH4/no_robots`, CC BY-NC 4.0.
