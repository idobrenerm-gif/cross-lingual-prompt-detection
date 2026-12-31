# Progress Log

Newest entries on top. Format: `## YYYY-MM-DD — Name — short title`, followed by bullets of what was done and what's next.

---

## 2026-12-31 — Oren — f3: both judges go into the final, pull request 31 merged (with Claude)
- Ido approved (stated by Oren): the final reports Gemini Helium and Gemini Neon together, with one conclusion, that neither detects the prompt language significantly better than chance (D-053).
- Pull request 31 merged into `main`. `README.md` and `docs/PROJECT.md` (methods, item 5) now name both judges.
- Still open: whether Neon also enters the f7 table (`docs/OPEN_QUESTIONS.md`). f7 was not changed.

## 2026-12-31 — Oren — f3 robustness check: Gemini Neon gives the same conclusion (with Claude)
- The run followed the rules written on 2026-12-30: one extra model, `gemini-4-neon-medium`, everything else as for Helium (D-049). All 1,192 test answers scored in both modes. Branch `oren/f3-neon`, pull request 31 (not merged yet).
- Test AUC, Neon (Helium): gpt-5-mini zero-shot 0.531 (0.517), few-shot 0.539 (0.529); Nemotron zero-shot 0.524 (0.508), few-shot 0.519 (0.500). Neon is 0.010 to 0.019 higher in every cell, but no difference is significant (p 0.25 to 0.49).
- Neon is not shown to beat chance: after Holm over the 4 cells the smallest p is 0.12. Without the correction one interval is just above 0.5 (gpt-5-mini few-shot, [0.503, 0.574]); report it with the correction.
- On Nemotron Neon is below the 12 surface features and DictaBERT (p <= 0.001 for both, both modes); on gpt-5-mini no difference is significant. Examples do not help (few-shot minus zero-shot +0.008 and -0.005).
- The two judges rank the answers alike (Spearman 0.72 to 0.81), and both call most answers English.
- Results: `results/metrics/f3_llm_judge_neon.md`, `results/metrics/f3_judge_neon_vs_helium.md`. New in `src/evaluation/llm_judge.py`: `--model` and `compare`. f7 covers Helium only and was not changed.
- Checked: AUCs recomputed from the raw calls; full test suite passed (one test skipped, `peft` is not installed on Oren's computer). The run was spread over several quota windows and one restart; calls that failed on quota or restart were sent again.
- Next: Ido confirms whether Neon goes into the final (`docs/OPEN_QUESTIONS.md`).

## 2026-12-31 — Ido — f9: DPO models with 3 seeds, results (with Claude)
- The Kaggle notebook ran (T4 x2, commit bc891f7): six trainings, none failed. With the f2 runs that is 3 seeds per model. New `src/evaluation/dpo_seeds.py`; results in `results/metrics/f9_dpo_seeds.md`. Test answers, reporting only (D-041).
- Mean test AUC (SD over seeds) on gpt-5-mini | Nemotron answers: trained on gpt-5-mini 0.506 (0.001) | 0.542 (0.003); on Nemotron 0.499 (0.002) | 0.564 (0.004); joint 0.501 (0.002) | 0.565 (0.001).
- The f2 to f5 numbers do not depend on the seed. DPO-like training stays at chance on gpt-5-mini with every seed (each interval includes 0.5) and weak but above 0.5 on Nemotron. Joint training does not help.
- The SD covers the training seed only. The interval over prompts, about ±0.03 per run, is the uncertainty to report.
- Checked: the runs differ only in the seed, every run scored all 1,192 test answers, and the AUC computed again from the scores matches each run's file.
- f9 stays open: Oren's part is unchanged.

## 2026-12-31 — Ido — f17: result, token features replace f12_all by the rule (with Claude)
- The notebook ran on Kaggle (T4, commit 4927b7c) and scored all 4,768 train answers. Results: `results/metrics/f17_token_llr.md`. Train only; the test set and f14 were not used.
- Out-of-fold AUC, `f12_all` to `f17`: gpt-5-mini 0.661 to **0.672** (+0.011 [+0.004, +0.017], Holm p 0.004); Nemotron 0.675 to **0.676** (+0.001 [-0.003, +0.005], p 0.710). The rule fixed before the run picks **`f17`**: a higher average, a significant gain for one generator and no loss.
- The gain is small and only for gpt-5-mini. For Nemotron the token features add nothing measurable. Length-matched AUC: 0.672 and 0.655; with swapped labels about 0.5.
- **One check was changed after the scores existed, before any AUC was seen.** The code required a correlation above 0.99 between the summed token ratios and the f16 ratios; it was 0.966, so the run stopped. The log-probabilities themselves agree (0.9998 for each prompt, same token counts, no bias); the f16 totals subtract two separate 8-bit passes in other batches and differ by about 1 nat, which is large next to the ratio. That 8-bit noise is the cause is likely, not proven. The check now requires 0.999 per prompt and 0.95 for the ratio, and still catches swapped prompts and misaligned answers. The decision rule did not change.
- Extra run after the result, descriptive only: with the DictaLM 2.0 ratio of the new run in place of the f16 one, `f12_all` gets 0.664 and 0.675, and `f17` 0.676 and 0.675. So the gain for gpt-5-mini is not only a cleaner measurement of the ratio.
- Consequence: scoring the test part and f14 for the frozen detector now also needs token scores of DictaLM 2.0 (`SEALED` in the notebook).

## 2026-12-31 — Ido — f17: token-level features, code and notebook ready, not run yet (with Claude)
- Second of the three improvements of D-052. New `src/evaluation/token_llr.py`, `tests/test_token_llr.py` and `notebooks/10_token_llr_f17_gpu.ipynb` (Kaggle or Colab). **No result yet: the token scores do not exist.**
- Fixed before the run, in the docstring: DictaLM 2.0; five features of the per-token ratio (spread, 3 highest, 3 lowest, first 5 tokens, share of positive tokens); one candidate, `f17` = `f12_all` + these features. It replaces `f12_all` only with a higher averaged AUC, a significant gain for at least one generator and no significant loss. This is stricter than the f16 rule, so that noise does not add features. Train only.
- The same script can score the c3 test part and f14 with the four models of `f12_all`, so that the frozen detector needs no further GPU run. This is off in the notebook (`SEALED = False`) until both agree; the files would stay unused until the freeze.
- Checked: with Qwen2.5-0.5B on 12 train answers the token values add up to the saved f12 totals (largest difference 0.0004); the tokenizers of the three f16 models split every answer of train, test and f14 the same way after both prompts; the comparison ran end to end on made-up token values, which were not kept, and gives the f16 AUCs for `f12_all` (0.661 and 0.675); the notebook's job cell ran with a stand-in for the scoring. Not checked: the run on a GPU.
- Next: Ido runs the notebook and unzips the result, then `python -m src.evaluation.token_llr --out results/metrics/f17_token_llr`.

## 2026-12-31 — Ido — f6: placement answers generated, not analyzed yet (with Claude)
- `data/raw/generations/f6_start/`: 596 of 596 ok for both generators (298 c3 test prompts x 2 conditions), nothing missing. Generation ended on 2026-12-30. Nemotron needed several passes; its 67 failed attempts (63 rate limits, 2 empty answers, 1 timeout, 1 token limit) stay in the file as `error` lines.
- Technical checks only: one ok answer per sample id, all prompts from `f6_inputs.jsonl`, every answer ended with `stop`, one served model and one settings hash per generator (`b81f5ea71990ca98`, `37e79cad4a18d866`; they differ from c2 because the prompt wording is part of the hash). No answer lacks Hebrew letters; 4 (gpt-5-mini) and 10 (Nemotron) are over 280 characters.
- **No result yet:** no detector was run on these answers. They belong to test prompts, so no detector or setting may be chosen from them.
- Next: run the frozen detectors on them (after f16 to f18) and compare with the c2 answers to the same prompts. The source-language part of f6 (Russian) is still not decided (`docs/OPEN_QUESTIONS.md`).

## 2026-12-30 — Ido — f14 answers generated, branch merged into `main` (with Claude)
- `data/raw/generations/f14_confirm/`: gpt-5-mini 1,200 of 1,200 ok, Nemotron 1,197 of 1,200. The three missing Nemotron answers (`dolly-10698` E, `dolly-13543` H, `no_robots-670132d3...` E) kept reaching the 4,096-token limit with an empty answer, so the retries were stopped and the settings were not changed. How to treat those prompts is part of the f15 rules (`docs/OPEN_QUESTIONS.md`).
- Technical checks only, nobody read the answers (D-051): one ok answer per sample id, all prompts from `f14_inputs.jsonl`, every answer ended with `stop`, one served model and one settings hash per generator, equal to c2 (`5718bb7cd46175a1`, `59f16a4365063205`). Per generator 4 answers have no Hebrew letters; 13 (gpt-5-mini) and 16 (Nemotron) are over 280 characters. Not cleaned yet.
- f6: gpt-5-mini 596 of 596 ok; Nemotron is still running on Ido's Mac. Those answers are not in the repo yet.
- Merged `main` into `ido/f12-f14-detectors` (both sides of the four docs files kept) and opened the pull request. README points to the results after the interim; notebooks 02 and 03 clone the renamed repo.
- Next: commit the f6 answers after a technical check, then f17. Oren: 30 translations in `data/samples/f14_review_check_1.csv` and the f15 rules.

## 2026-12-30 — Ido — f16: stronger language models improve the prompt-aware detector (with Claude)
- Oren ran the scoring notebook on Colab (branch `oren/f16-scores`, commit `6896851`). Checked: 4,768 lines per model, sample ids equal to the train part, no missing or non-finite values.
- Comparison on the c3 train part, out of fold; the test set was not used. Results: `results/metrics/f16_llr_models.md`.
- AUC, gpt-5-mini | Nemotron: f12 0.581 | 0.642; with Qwen2.5-7B 0.625 | 0.667; with DictaLM 2.0 0.639 | 0.656; with DictaLM 3.0 1.7B 0.621 | 0.660; **all four ratios together (`f12_all`) 0.661 | 0.675**.
- `f12_all` minus f12: +0.080 [+0.062, +0.097] and +0.033 [+0.022, +0.045], Holm p = 0.002 for both. Every candidate is better than f12 for both generators. On length-matched pairs `f12_all` keeps 0.661 | 0.652; with labels swapped within prompts the mean is 0.509 | 0.496.
- By the rule fixed before the run, `f12_all` goes on. Its AUC is slightly optimistic, as the best of 5 candidates on the same data.
- Next: f17, with DictaLM 2.0 as the single model. It is the best single model by the averaged AUC, by a very small margin (0.647 vs 0.646 for Qwen2.5-7B). The saved files hold only totals per answer, so f17 needs token-level scores from another GPU run.

## 2026-12-30 — Ido — f9: Kaggle notebook for repeated DPO runs, not run yet (with Claude)
- New `notebooks/09_dpo_seeds_f9_kaggle.ipynb`, on Kaggle because Ido's Colab GPU quota ran out. It trains the gpt-5-mini, Nemotron and joint DPO models again with seeds 20261203 and 20261204 (the f1 seeds), f2 settings, and scores the test answers of both generators. With the existing runs that gives 3 seeds per model. Reporting only (D-041).
- Two trainings run at a time, one per T4. Each process sees one GPU, because with two the trainer would split the batches and change the f2 settings.
- Checked locally: a real training on 8 train prompts with the notebook's own code; the queue, the failure report and the zip with a stand-in for the long trainings. Not checked: the run on Kaggle.
- Next: Ido runs it once and unzips the result; then mean and standard deviation per model for f9. Oren's part of f9 is unchanged.

## 2026-12-30 — Ido — f16: code and notebook for stronger language models, not run yet (with Claude)
- First of the three improvements of D-052. New `src/evaluation/llr_models.py`, `tests/test_llr_models.py` and `notebooks/08_llr_models_f16_colab.ipynb`. **No result yet: none of the three models has been run.**
- Models, fixed before the run: Qwen2.5-7B, DictaLM 2.0 (7B, Hebrew) and DictaLM 3.0 1.7B (Hebrew). The two 7B models run in 8 bits to fit a T4. Candidates, the rule that picks one and the tests are in the docstring of `llr_models.py`. Train only.
- `prompt_aware.py`: `cached_llr` takes any model and `analyse` any feature sets. `perplexity.answer_losses` now stops on a non-finite loss.
- Checked: the f12 AUCs are unchanged; scoring 3 prompts again with Qwen2.5-0.5B gives the saved values; the comparison ran end to end on made-up scores, which were not kept; the tokenizers of the three models split every train answer the same way after both prompts. Not checked: 8-bit loading and the notebook itself, which need a GPU.
- Next: push the branch (the notebook clones it), Ido runs the notebook once on Colab and unzips the result, then `python -m src.evaluation.llr_models --out results/metrics/f16_llr_models`.

## 2026-12-30 — Ido — f6: placement variation ready, generation queued (with Claude)
- New `configs/prompt_template_start.yaml`: "Answer in Hebrew." / "ענה בעברית." comes before the prompt instead of at the end, in both conditions; the wording and the length instruction do not change. No change to `src/data/generate.py` (it already takes `--template`); a test checks that only the place differs.
- `data/processed/f6_inputs.jsonl`: the 298 c3 test prompts, so each answer can be compared with the c2 answer to the same prompt. 596 answers per generator. Proposed by Claude, approved by Ido the same day. No detector or setting may be chosen from these answers.
- Checked: dry run and tests; the settings hashes of the main setup are unchanged, so the running f14 generation is not affected.
- Russian is not prepared: still an open question (`docs/OPEN_QUESTIONS.md`).
- Generation is queued on Ido's Mac: for each generator it starts when f14 ends there (both use the same NVIDIA limit). Command:
  `python -m src.data.generate run --inputs data/processed/f6_inputs.jsonl --run-name f6_start --template configs/prompt_template_start.yaml`

## 2026-12-30 — Ido — f14: confirmation set translated, generation running (with Claude)
- Oren approves f14 (stated by Ido, D-051). `python -m src.data.translation_sample --stage f14` drew 600 prompts (seed 20261230, 200 per task type), none from the pilot or c1. One drawn prompt had the same text as a c1 prompt apart from punctuation, so it was excluded and the sample drawn again before any translation.
- Translation: 600 of 600 ok, `claude-opus-5-5`, settings hash `48e11770e2ce071c` (as in c1). Claude read the translations with a missing number, unusual length, extra line breaks or mostly Latin text. One was broken: `dolly-9089` came back with the name Gershwin in mixed Hebrew and Latin letters in all 7 attempts. The corrected line that the model itself wrote in 5 of them is used; the record has a `manual_fix` field.
- Generation: run name `f14_confirm`, 1,200 answers per generator, started on Ido's Mac. Served models and settings hashes equal those of c2. **Not finished yet.** The answers are not to be read or trained on before the detectors are frozen.
- Next: Oren fills in `data/samples/f14_review_check_1.csv` (30 translations) and writes the f15 rules; Claude checks the counts when generation ends.

## 2026-12-30 — Ido — f12 and f13: prompt-aware detector and e5 classifier, train only (with Claude)
- New `src/evaluation/prompt_aware.py` and `tests/test_prompt_aware.py`. Report: `results/metrics/f12_f13_detectors.md`; out-of-fold scores: `results/predictions/f12_f13_detectors_train_oof.jsonl`. **The test set was not used**, so neither task is finished.
- Out-of-fold AUC, gpt-5-mini | Nemotron: surface features 0.520 | 0.587; f12 0.581 [0.565, 0.598] | 0.642 [0.626, 0.658]; e5 (f13) 0.544 | 0.563; f12 with e5 0.598 | 0.620.
- f12 minus surface: +0.062 [+0.043, +0.081] and +0.055 [+0.043, +0.068], Holm p 0.002 for both. Among answers of similar length f12 gets 0.576 and 0.612, and labels swapped within prompts give 0.50.
- e5 alone: no significant gain on gpt-5-mini after correction (+0.024, Holm p 0.091) and significantly worse than the surface features on Nemotron (-0.023, Holm p 0.005). Added to f12 it raises the AUC on gpt-5-mini and lowers it on Nemotron; those two differences were not tested.
- Where the f12 signal comes from: on gpt-5-mini mostly the likelihood ratio (0.564 alone); on Nemotron the ratio (0.587) and the word overlap (0.569) each add to the surface features.
- Limits: f12 needs the prompt in both languages, so it is not comparable one to one with the answer-only methods. Part of the cue may be the wording of our translation. The feature sets follow the earlier trial on the same train data, so the numbers may be slightly optimistic; the confirmation set is the real check.
- Next: freeze the versions, then score the test set once.

## 2026-12-30 — Ido — New tasks f12 to f15 after a trial of new detectors on train (with Claude)
- Ido asked whether more data, another model or another idea could give a stronger result. Claude ran one-off trials on **train only** (fixed c3 folds, grouped by prompt); the test set was not used. The scripts are not in the repo; f12 and f13 will add proper code.
- Out-of-fold AUC, gpt-5-mini | Nemotron: 12 surface features 0.521 | 0.587; e5 embeddings + LR 0.555 | 0.571; surface features + word overlap with the prompt + likelihood ratio under Qwen2.5-0.5B (answer given the English prompt vs given the Hebrew prompt) 0.583 | 0.645; the same plus e5 0.603 | 0.629.
- Checks on the last two: labels shuffled within prompts give 0.50 to 0.51; length-matched AUC (within 10 characters) is 0.576 and 0.605 on gpt-5-mini, 0.614 and 0.594 on Nemotron.
- Learning curves of the surface, TF-IDF and e5 models rise by about 0.01 or less per doubling of the train prompts, so more training data alone is not expected to change the picture.
- Limits: several variants were tried, so these numbers may be slightly optimistic. The overlap cue may partly reflect the wording of the translated prompts.
- Board and `docs/ROADMAP.md`: added f12 (prompt-aware detector) and f13 (e5 classifier), which Ido and Oren want to try, and f14 and f15 (confirmation set), which are proposals (`docs/OPEN_QUESTIONS.md`). f10 now also depends on f12 and f13.
- Later the same day, at Ido's request, the open tasks were split again: generation and training to Ido, statistics and analysis to Oren (f6, f14 to Ido; f10, g4 to Oren; f9 and f15 shared, with the parts written on the board). f8 now also depends on f6 and f12, and f9 on f12. Oren has not confirmed yet (`docs/OPEN_QUESTIONS.md`).
- Next: f12 and f13.

## 2026-12-30 — Ido — f4 and f5: DPO results on test (with Claude)
- Ido ran `notebooks/07_dpo_f4_f5_colab.ipynb` once on Colab (T4), settings unchanged. Scores: `results/experiment_logs/f2_dpo/*_final_both*`; report: `results/metrics/f4_f5_transfer.md`. The trained adapters are kept by Ido, outside the repo.
- The retrained per-generator models match f2: same test AUC (0.506 and 0.565), Spearman of the scores 1.000 and 0.993.
- f4, joint minus own: gpt-5-mini 0.499 vs 0.506 (-0.007 [-0.032, +0.017]), Nemotron 0.566 vs 0.565 (+0.001 [-0.014, +0.016]). One joint DPO model does as well as two separate ones; on gpt-5-mini neither is above chance. DictaBERT (d4) shows the same pattern.
- f5, DPO transfer: gpt-5-mini to Nemotron 0.544 [0.512, 0.576] (Holm p 0.058), Nemotron to gpt-5-mini 0.497 [0.472, 0.523]. No significant loss against the own model, but there was little to lose.
- Exploratory, added after seeing the results, one-off with `dpo_analysis.matched_auc` (answers within 10 characters): every DPO model is at chance on both generators, 0.503 to 0.508, all intervals include 0.5. So the DPO signal on Nemotron, and its apparent transfer, are explained by answer length (H answers are longer there, and the score falls with length).
- Correction to the entry below: with DPO in the table the Holm p of the surface features (joint minus own, Nemotron) is 0.0504 instead of 0.042, so no f4 difference is significant.
- Conclusion: no evidence of a cue shared by the two generators beyond length.
- Limits: one training seed, one small model; the joint model saw twice as many pairs.
- f4 and f5 are checked off on the board. Next: review and merge the pull request.

## 2026-12-30 — Ido — f4 and f5: code, notebook and the results that need no training (with Claude)
- Branch `ido/f4-f5-transfer`. New `src/evaluation/transfer.py`, `tests/test_transfer.py` and `notebooks/07_dpo_f4_f5_colab.ipynb`; `src/training/dpo_c3.py` got `--score-both` (scores the held-out answers of both generators) and `--save-adapter`. Partial results: `results/metrics/f4_f5_transfer.md`.
- **The DPO models of f4 and f5 are not trained yet.** One notebook run covers both tasks: three models (gpt-5-mini, Nemotron, both), f2 settings, each scored on the test answers of both generators. The per-generator models are trained again because the f2 models were not kept; the f2 scores stay the reported ones, and the agreement of the two runs is reported.
- Rules fixed before that run are in the docstring of `transfer.py`. The joint model sees twice as many pairs, so f4 does not isolate the effect of mixing generators.
- Joint minus own, test AUC, methods already available: DictaBERT (d4) +0.007 [-0.025, +0.039] on gpt-5-mini and -0.005 [-0.023, +0.013] on Nemotron. The surface features lose slightly on Nemotron (-0.010 [-0.017, -0.003], Holm p 0.042). No method gains from joint training.
- Transfer of the simple methods: trained on gpt-5-mini and tested on Nemotron, the surface features fall from 0.609 to 0.525 (-0.084 [-0.118, -0.050], Holm p 0.002). Length alone gives 0.402 [0.377, 0.427], below chance: the length cue learned on gpt-5-mini points the wrong way in Nemotron. In the other direction no loss is significant, but the own-generator AUCs on gpt-5-mini are close to 0.5 to begin with.
- Perplexity: the E - H difference has opposite signs in the two generators, on train and on test. Only the test intervals exclude zero in both; on gpt-5-mini train the interval includes zero. So a direction learned on one generator does not carry over to the other (AUC 0.478 and 0.467).
- DictaBERT transfer was not run; the board asks for DPO and perplexity only.
- Checked: all tests pass; a local trial of the joint model on 10 prompts of train, scored on fold 0, ran end to end. The notebook itself has not run on Colab.
- Next: Ido runs the notebook once, then rerun `transfer.py` and check off f4 and f5.

## 2026-12-30 — Oren — f3 robustness check planned: one more judge model, Gemini Neon (rules written before the run)
- Question: does the f3 result (Gemini Helium at chance) hold for a second model? Chosen by Oren; not confirmed by Ido yet (`docs/OPEN_QUESTIONS.md`).
- Setup: `gemini-4-neon-medium`; prompt, 6 examples, effort level and test set (1,192 answers, zero-shot and few-shot) as for Helium (D-049). Only the model changes.
- Rules: this is the only extra judge model. Both models are reported whatever the result. Zero-shot runs first; if the weekly plan quota runs out, the missing mode is reported as not run. Neon stays a robustness check: it does not replace Helium.
- Before the run, 4 calls on one train prompt confirmed that the model works; no test answer was judged. Branch `oren/f3-neon`.

## 2026-12-30 — Oren — f7: definition of the detectability score confirmed
- Oren confirmed the score as defined and run by Ido (D-050); the question is closed in `docs/OPEN_QUESTIONS.md`. No code or results changed.

## 2026-12-30 — Oren — f3 closed: judge setup approved, pull request merged
- Ido approved the f3 setup (D-049) and merged pull request 22. f3 is marked done in `docs/ROADMAP.md`.
- Still open: whether to add a stronger Gemini model as a robustness check (`docs/OPEN_QUESTIONS.md`).

## 2026-12-30 — Ido — f2 final run on test, and f7 with all methods (with Claude)
- Ido ran `notebooks/06_dpo_f2_final_colab.ipynb` once, settings unchanged. DPO test AUC: gpt-5-mini 0.506 [0.475, 0.537], Nemotron 0.565 [0.539, 0.590]. Scores: `results/experiment_logs/f2_dpo/*_final*`. The weak hint for gpt-5-mini on fold 0 did not hold on test.
- The branch `ido/f7-statistics` now contains f1 and f3 (Oren) and `main`. `results/metrics/f7_detectability.md` and the figure cover all 9 methods on the same 1,192 test answers.
- No method beats the 12 surface features on either generator. A gain of 0.05 is excluded for every method, except DictaBERT on gpt-5-mini, where the interval just reaches it (+0.014 [-0.023, +0.052]).
- On Nemotron, DPO (-0.045), TF-IDF words, untrained perplexity and both Gemini judges are significantly below the surface features after Holm correction.
- On gpt-5-mini, DictaBERT is the only method above chance after Holm correction (0.548, p 0.029).
- Detectability score, by the rule fixed in advance (DictaBERT, d4 seed): gpt-5-mini 0.548 [0.518, 0.578], Nemotron 0.615 [0.585, 0.645]; difference +0.067 [+0.026, +0.108].
- The choice of method is close: mean fold-0 AUC 0.575 for DictaBERT and 0.571 for the surface features. With the mean of the 3 seeds DictaBERT gets 0.570 and the surface features would be chosen (scores 0.534 and 0.609). The conclusion is the same either way. The rule was not changed after the results.
- Next: Oren confirms the score definition; merge the open pull requests.

## 2026-12-30 — Ido — f2: DPO-like training on folds 1-4, results on fold 0 (with Claude)
- Ido ran `notebooks/04_dpo_f2_colab.ipynb` (T4, about 13 minutes per generator, the lecturer's settings, one seed). Scores: `results/experiment_logs/f2_dpo/`. Analysis: `src/evaluation/dpo_analysis.py`, report `results/metrics/f2_dpo_fold0.md`. The test set was not used. Committed on `ido/f7-statistics`, because the analysis uses the f7 code.
- AUC on 240 unseen prompts: gpt-5-mini 0.531 [0.498, 0.564], Nemotron 0.570 [0.541, 0.599]. On prompts seen in training: 0.853 and 0.808, so the model partly memorises.
- Nemotron: below the 12 surface features by 0.048 [0.015, 0.082]. The DPO score mostly follows length (Spearman -0.61): among answers of similar length its AUC is 0.513 [0.466, 0.561], and adding it to length or to the surface features does not help.
- gpt-5-mini: no significant difference from the surface features (+0.007 [-0.039, +0.054]). Adding the DPO score to them gives +0.033 [+0.001, +0.066], p 0.037, not corrected for several comparisons. A weak hint, not a finding.
- f7 rerun: on fold 0 the surface features are still the method of the detectability score.
- Ido decided: one final run with the lecturer's settings, no tuning (train on all of train, score the test set). New `notebooks/06_dpo_f2_final_colab.ipynb`; its cells were checked locally with a stand-in model, not on Colab.
- Next: Ido runs the notebook once; then rerun f7, which reads the final scores.

## 2026-12-30 — Ido — f7: statistics and detectability score, code ready before the final results (with Claude)
- New `src/evaluation/detectability.py` and `tests/test_detectability.py`, branch `ido/f7-statistics` (on top of `ido/f1-dictabert-seeds`). Provisional results: `results/metrics/f7_detectability.md`, figure `visuals/result_figures/f7_auc_by_method.png`.
- Rules fixed before the f1, f2 and f3 results: the score of a generator is the test AUC of one method, the same for both generators, chosen by mean AUC on fold 0 of train. Bootstrap over prompts against chance and against the surface features, exact McNemar per prompt, Holm correction.
- Provisional, without DictaBERT, DPO and Gemini: the chosen method is the 12 surface features, with scores 0.534 [0.506, 0.562] (gpt-5-mini) and 0.609 [0.581, 0.638] (Nemotron). Nemotron is easier to detect: +0.075 [+0.035, +0.116].
- After Holm correction no method is above chance on gpt-5-mini yet; no method beats the surface features on either generator.
- Next: run again when f1, f2 and f3 arrive. The expected file names are in `METHODS` in the script.

## 2026-12-30 — Oren — f1: DictaBERT with 3 seeds, results (with Claude)
- Oren ran `notebooks/05_dictabert_f1_colab.ipynb` in his own Colab: all 12 runs finished, with the seeds, settings and code unchanged. Results: `results/metrics/f1_dictabert.md` and `.json`; a score per answer: `results/predictions/f1_dictabert_*` (12 files).
- Test AUC, mean over 3 seeds (SD): gpt-5-mini 0.543 (0.006), Nemotron 0.616 (0.002). The single d4 run got 0.548 and 0.615; the first seed here is the d4 seed and gives the same scores.
- Fold 0 of train, trained on folds 1-4: gpt-5-mini 0.530 (0.010), Nemotron 0.609 (0.006). These are the numbers to compare with f2.
- The SD covers the training seed only. The bootstrap interval over prompts is much wider, about ±0.03 for each run. On gpt-5-mini the fold 0 interval of one of the 3 seeds includes 0.5 (0.519 [0.489, 0.551]).
- Checked: sample ids and labels in the 12 prediction files match the c3 data, and the AUCs recomputed from them match the report.
- Next: Ido compares f2 with DictaBERT on fold 0 and reruns f7 with these files.

## 2026-12-30 — Ido — f1: DictaBERT 3-seed script and Colab notebook (with Claude)
- New `src/training/bert_seeds.py`, `tests/test_bert_seeds.py` and `notebooks/05_dictabert_f1_colab.ipynb`, branch `ido/f1-dictabert-seeds` (on top of `ido/f2-dpo`).
- d4 settings, 3 seeds per generator, reported as mean and SD. Scored on test (as in d4) and on fold 0 of train, so f2 can be compared with DictaBERT before the test set is used.
- Checked locally with a stand-in for training; not run on Colab yet. Expected about 30 minutes on a T4 (d4 took 148 to 164 s per model).
- Next: Ido runs the notebook after f2.

## 2026-12-30 — Ido — f2: DPO-like training script and a 50-pair trial (with Claude)
- New `src/training/dpo_c3.py` and `tests/test_dpo_c3.py`, branch `ido/f2-dpo` (on top of `ido/f11-perplexity`). New packages `trl` and `peft`; installing them moved `transformers` from 5.25.0 to 5.27.1.
- E is "chosen", H is "rejected". Every answer gets the same fixed prefix, because without a prompt trl uses the words both answers share at the start. Score = log-probability in the trained model minus the original model.
- By default the script trains on folds 1-4 of train and scores fold 0; the test set is read only with `--final`.
- Trial on Nemotron, 50 train pairs, the lecturer's settings (LoRA r=16, learning rate 1e-5, 3 epochs, batch 2): AUC 0.999 on the pairs it was trained on, 0.528 [0.438, 0.616] on 50 unseen prompts. The pipeline works and the model memorises a small set; the trial is too small to say anything about the signal. The test set was not used.
- Time on Ido's Mac (M5, 16 GB): about 1.7 s per step, so roughly 40 to 50 minutes per generator.
- New `notebooks/04_dpo_f2_colab.ipynb`: trains on folds 1-4 (952 pairs) and scores fold 0 for each generator, results in `results/experiment_logs/f2_dpo/`. Its cells were checked locally with a stand-in model; it has not run on Colab yet.
- Next: Ido runs the notebook, then choose the settings on fold 0 and run `--final` once.

## 2026-12-30 — Ido — f11: perplexity with untrained Qwen2.5-0.5B (with Claude)
- New `src/evaluation/perplexity.py` and `tests/test_perplexity.py`, branch `ido/f11-perplexity`. Results: `results/metrics/f11_perplexity.md`; a score per answer: `results/predictions/f11_perplexity_scores.jsonl` (5,960 answers).
- Scores agree with the lecturer's one-by-one code on 40 random answers (loss differs by less than 0.0001).
- Test AUC: gpt-5-mini 0.522 [0.498, 0.547], Nemotron 0.533 [0.505, 0.561], joint 0.506 [0.486, 0.525]. Train AUC: 0.508, 0.516, 0.504. The direction was chosen on train.
- The direction is opposite in the two generators (E lower in gpt-5-mini, E higher in Nemotron); on gpt-5-mini train the difference is not distinguishable from zero.
- Nemotron: below DictaBERT by 0.082 and below the length baseline by 0.065. gpt-5-mini: no significant difference from any earlier model.
- Length explains little: Spearman with length is between -0.09 and +0.02, and the length-matched test AUC (within 10 characters) is 0.532 and 0.528, with intervals that include 0.5.
- `e8_checks.caliper_auc` now accepts any model's scores; its e8 results are unchanged.
- Conclusions:
  - Untrained perplexity is a weak score for one answer. It answers the lecturer's first suggestion and is the reference point for f2.
  - The numbers do not show that BERT is unsuitable: DictaBERT still has the highest test AUC for both generators (0.548 / 0.615; one untuned seed). It does not significantly beat the 12 surface features either (+0.014 / +0.006), so a weak signal in the data is a more likely limit than the encoder.
  - The opposite directions are a reason to train f2 per generator first and jointly only in f4.
- Expectation for f2, written before running it: about DictaBERT level (0.55 / 0.61), since it learns from the same 1,192 prompt pairs per generator. A clear gain on gpt-5-mini would be the interesting result, because length does not help there. With 298 test prompts a gain of 0.02 to 0.03 cannot be shown.
- Notes for f2: score an answer by log-probability in the trained model minus the original model; report the length-matched AUC, because Nemotron's H answers are longer; make all choices on train.
- Exploratory, not pursued (D-047): summing DictaBERT scores over 20 test answers of one condition and a known generator gives AUC of about 0.73 (gpt-5-mini) and 0.91 (Nemotron; length alone 0.86). One-off simulation on test predictions, no script in the repo, not for the slides.
- Decisions D-047 and D-048 recorded; `docs/PROJECT.md` updated. f11 is checked off on the board.
- Next: f2, starting with a run on 50 train pairs (needs `trl` and `peft`).

## 2026-12-26 — Ido — Lecturer's interim feedback recorded, board and roadmap updated (with Claude)
- The interim presentation took place on 2026-12-16 (e8 done). The lecturer's feedback and his email of the same day are in `docs/LECTURER_SPEC.md`: move from BERT to perplexity, and optionally train a model with DPO-like training.
- The shared board was updated to a proposed plan: new task f11 (perplexity), f2 is now DPO-like training of Qwen2.5-0.5B, f1 is reduced to a comparison model, f4, f5 and f9 adapted, new dates for e9 to g4. `docs/ROADMAP.md` mirrors it.
- Not agreed by both yet, so nothing was added to `docs/DECISIONS.md` and `docs/PROJECT.md` is unchanged. The points for Oren are in `docs/OPEN_QUESTIONS.md` (2026-12-26).
- No code, data or results changed; perplexity and DPO have not been run.
- Next: Oren confirms or changes the plan; then f11.

## 2026-12-30 — Oren — f3: Gemini as an LLM judge without training, zero-shot and few-shot (branch `oren/f3-gemini-judge`)
- New `src/evaluation/llm_judge.py`, config and prompt in `configs/llm_judge.yaml`, tests in `tests/test_llm_judge.py`. The judge sees one Hebrew answer per call (never the prompt, the generator or the paired answer) and returns 0-100, how likely the answer came from the English prompt; the score is used for AUC like the trained models' scores.
- Route: `gemini-helium-medium` through the Antigravity CLI (`agy` 1.6.6, headless) on Oren's paid Google AI Pro plan, no API key and no extra payment. The Vertex AI plan was dropped: Google's $300 credit does not pay for Gemini for trials opened on or after 2026-11-16 (https://docs.cloud.google.com/free/docs/free-cloud-features, read 2026-12-30). A custom agent replaces the Antigravity system prompt; its only tool is `finish`, which returns the score. Calls run in a folder outside the repo, so the judge cannot read the labels.
- Few-shot: 6 examples, 3 train pairs (3 per label), one pair per task type, drawn with a fixed seed. The board says 5; 6 keeps the labels balanced.
- Protocol: pilot on 20 train answers per mode to check the pipeline; prompt and settings not changed after it; then the full c3 test set once (1,192 answers x 2 modes; the board says 300), same answers as d3 and d4. 2,384 of 2,384 calls ok on the first attempt, about 42 minutes. An earlier pilot attempt returned no scores because the agent lacked the `finish` tool; fixed before any test call.
- Test AUC [95% CI], zero-shot | few-shot: `gpt-5-mini` 0.517 [0.483, 0.551] | 0.529 [0.492, 0.567]; Nemotron 0.508 [0.472, 0.545] | 0.500 [0.460, 0.540]; both 0.510 [0.486, 0.534] | 0.516 [0.488, 0.542]. No CI excludes 0.5.
- The examples do not help: few-shot minus zero-shot +0.005 [-0.017, +0.027] on both generators.
- Against DictaBERT (d4, same answers): Nemotron -0.107 zero-shot and -0.115 few-shot (p < 0.001), joint -0.074 and -0.068 (p <= 0.001). On `gpt-5-mini` the judge is not distinguishable from DictaBERT (-0.031, p 0.19; -0.019, p 0.46). On Nemotron it is also below every d3 baseline and length-only.
- The judge calls 79-90% of the answers English-prompted, and scores longer answers higher (Spearman +0.18 to +0.31). In Nemotron the longer answers come from the Hebrew prompt (d1), so this lean points the wrong way there. At similar lengths (within 10 characters) no judge CI excludes 0.5.
- By task type only zero-shot short writing is above chance (`gpt-5-mini` 0.577 [0.514, 0.642]; joint 0.551 [0.502, 0.598]); with 18 such cells and no correction, read it as noise until repeated.
- Reading: this off-the-shelf model with this prompt does not detect the prompt language; the weak signal needs training. It is one model at one effort level, one prompt and one run per answer; a stronger model or another prompt was not tested. The CLI reports only the model slug, not a pinned version.
- Output: `results/metrics/f3_llm_judge.{json,md}`, scores in `results/predictions/f3_judge_*_test.jsonl`, raw records in `results/experiment_logs/f3_judge/` and `f3_pilot/`.
- Next: Ido confirms the f3 choices (`docs/OPEN_QUESTIONS.md`); merge the pull request; Oren marks f3 done on the board.

## 2026-12-16 — Ido — Repo cleanup for readers (with Claude)
- `README.md` rewritten: presentations first, then interim results, a map of the repo and how to run.
- `slides/` now holds one deck per milestone: `proposal.*` and `interim.*`. `interim.pptx` is new; its slide text matches `interim.html`, which is the revised deck (D-046) with the figures embedded. `interim.pdf` re-printed from it.
- Removed from `main`, still at commit `e122d3f`: `slides/interim/` (original deck, revision notes, e2 slide), `archive/v1-impostor-detection/`, and `docs/` MODEL_OPTIONS, MODEL_ROLES_MEETING, E7_BOT_REVIEW, E1_RESEARCH_RUN, B3_TRANSLATION_RUN. Older entries still name them.
- `d4-dictabert/` was a second copy of notebook 03 with the same code plus the run's output; that copy replaces the one in `notebooks/`.
- No results, data or code logic changed.

## 2026-12-16 — Ido — Last check of the revised interim deck before the presentation
- Claude checked the rendered slides and searched the metric files for every 3-decimal number on the slides: all found (the two exceptions are DOI digits). This checks presence, not that each number sits in the right cell.
- Round-5 edits (`slides/interim/README.md`): slide numbers in the footers, one contradictory phrase on slide 11. PDF re-exported.
- Error-review rule (E at least 20% longer, or E a list and H running text) against the first-pass labels: two of the 30 pairs do not fit, E06 (label none, E +28%) and E23 (label length, E only +17%, both running text). E18 and E30 are under 20% but E is a list and H is not, so their label stands. If both are relabelled the totals stay 13 / 14 and the split becomes 5 / 8 and 8 / 6. Both were relabelled in the review (next bullet). The list check was read only for these pairs.
- Ido and Oren read all 30 error pairs together and set the final labels: 28 kept, 2 changed (E06 to "E longer", E23 to "no visible cue"). Totals stay 13 / 14 / 2 / 1; split 5 / 8 and 8 / 6. Updated: `results/metrics/e8_error_groups.md`, slide 13 and its notes, PDF.
- Slide 15: the zero-shot / few-shot LLM judge (Gemini, D-030) moved from the "if time" row to its own core row, owner Oren, due 2026-12-24 (D-046). PDF re-exported.
- Ido noticed that slide 14 tested hypotheses the deck never stated. They are now written out on slide 14, and the main one on slide 2 (sources: the updated proposal deck for 1, 2 and 4; D-034 and the plan for 3 and 5). Approved by Oren (D-046).
- `ido/e8-review-fixes` goes into `main`, so the repository link on slide 16 shows this deck.
- Still open: the time limit and timed rehearsal.

## 2026-12-14 — Ido — Second review of the revised interim deck (mock audience) and round-4 wording fixes
- Ido asked Claude to review `slides/interim/interim_revised_deck.html` as a critical audience against the lecturer's midterm guide, then to apply only the fixes that need no work or decision by Ido and Oren. Branch `ido/e8-review-fixes`, nothing committed in this session.
- Checked: every number on slides 6–13 matches `d3_baselines.md`, `d4_dictabert.md`, `e8_checks.md`. All five references exist (ACL Anthology, arXiv); the related-work cells of Guo, Valentini and Sun are supported by the papers' full text, except two that are our reading (Sun "English only", "10K per model").
- Main findings of the review (not fixed, need both of us; see `docs/OPEN_QUESTIONS.md`):
  1. The plan slide puts the zero/few-shot LLM judge, extra judges and the lecturer's variations (suffix placement, another source language) in one "if time, dropped first" row, while `docs/ROADMAP.md` lists them as things the lecturer checks in the final presentation (at least 3 methods incl. zero/few-shot).
  2. The verdict on H2 rests on one untuned DictaBERT seed; the bootstrap CIs do not include training variance. No `torch` on Ido's Mac, so no seeds were run today.
  3. The 30 error labels are one pass by Claude and still unread by us; the largest group ("no visible cue", 14 of 30) has no core fix in the plan (the noise floor is optional, D-045).
  4. Slides are dense (24–26 px text) and the speaker notes hold 200–330 words on "~1 min" slides; the time limit is not in the guide or the repo; the timed rehearsal (e7) is still open.
  5. At AUC 0.55–0.61 the deck does not say what the number is good for; the translation confound has no evidence yet (planned).
- Round-4 edits to the deck (list in `slides/interim/README.md`); PDF re-exported (16 pages). The one factual fix: slide 3 said the proposal planned "225 prompts"; the updated proposal deck (`slides/proposal.pptx`) planned 1,500 prompts, 9,000 answers and a 70/15/15 split, and 225 was the test size. The same deck planned a translation audit of 60 pairs by two raters (we did 30 pairs, one blind rater) and an LLM judge with 3 + 3 examples; neither is on slide 3.
- New counts (one-off, from `data/raw/generations/c2_main/` and `data/processed/c3/train.jsonl`): answers with no Hebrew letters gpt-5-mini 3 E / 7 H, Nemotron 1 E / 2 H; Nemotron train mean length E 147.4, H 165.0.
- Not done: figure fonts (two scripts, needs visual tuning; the presentation is on Zoom), DictaBERT seeds, the batch-level analysis, any change to `docs/PROJECT.md` or `docs/ROADMAP.md`.
- Next: Oren reads the round-4 edits; both decide the open questions of 2026-12-14; read the 30 error pairs; timed rehearsal.

## 2026-12-14 — Ido — Deck review, e8 checks and round-3 fixes to the revised interim deck
- Ido asked Claude for a critical review of `slides/interim/interim_revised_deck.html` against the lecturer's midterm guide, then to fix what it found. Work is on branch `ido/e8-review-fixes` (not merged).
- New script `src/evaluation/e8_checks.py`, results `results/metrics/e8_checks.md` (test answers, reporting only, D-041):
  - `length_lr` (logistic regression on answer length) now has code; it reproduces the numbers of the 2026-12-08 entry (0.501 / 0.598 / joint 0.552).
  - `artifacts_hgb` (boosted trees, sklearn defaults, on the 12 artifact features): test AUC gpt-5-mini 0.514 [0.472, 0.557], Nemotron 0.558 [0.517, 0.600]; train CV 0.524 / 0.555. Worse than `artifacts_lr`, so the linear artifacts model stays the surface baseline to beat.
  - Length-matched AUC across prompts (every E answer against every H answer of the same generator within 10 characters; no tolerance = ordinary AUC): Nemotron DictaBERT 0.566 [0.527, 0.601], artifacts 0.558 [0.522, 0.593], length-only 0.508; DictaBERT minus artifacts +0.008 (p 0.76), minus length-only +0.058 (p 0.007). gpt-5-mini DictaBERT 0.544 [0.507, 0.582]; minus artifacts +0.028 (p 0.24), minus length-only +0.039 (p 0.038). Same at 5 and 20 characters.
  - **This changes the reading of the e7 length check.** e7 kept only prompts whose own two answers have the same length and found chance; those pairs are a small subset (98 / 62) and more alike (near-identical answers: Nemotron 23% vs 2% of the other pairs, gpt-5-mini 8% vs 1%). With every answer in play, about half of Nemotron's margin over chance survives length matching, and surface features still match DictaBERT. Post hoc check on the exploratory test set; tolerances fixed before looking.
- Error analysis redone on the per-generator models: `error_sample.py --model per_generator`, `results/metrics/e8_error_sample.md`, groups in `e8_error_groups.md` (13 E longer or more structured, 14 no visible cue, 2 name lost in transliteration, 1 content divergence). d5 (joint model) is unchanged. **Labels are one pass by Claude, not reviewed.**
- Figures (`src/evaluation/interim_figures.py`): `d4_auc_by_method.png` redrawn with the two new baselines; new `e8_auc_by_task.png`, `e8_length_matched_auc.png`.
- Deck: round 3 in `slides/interim/README.md` (slides 7–8 merged, new slide 10 by task type, slides 11–15 rewritten); `interim_revised.pdf` re-printed, 16 pages, every slide ends above the footer. Oren's version is commit `cd3bf76`.
- Review points with no fix yet: two generators where the lecturer asked for several; one untuned seed; no noise floor (repeat generations); the Valentini et al. numbers on slide 5 were not re-verified beyond the arXiv abstract.
- Later the same day: Ido, with Oren next to him, accepted round 3 and the plan dates (D-045). Cover date set to December 16, 2026 (the new presentation date); the third generator was taken out of the "if time" row (none met our requirements, D-031); DictaBERT tuning (f1) moved from Dec 15 to Dec 20 and the noise floor moved to the "if time" row, both on Ido's decision; PDF re-printed. `docs/PROJECT.md` milestone updated; the roadmap board still shows 2026-12-15 for f1; the roadmap board still shows 2026-12-09 for e8.
- Open (see `docs/OPEN_QUESTIONS.md`): the new error labels still need to be read by Ido and Oren.

## 2026-12-08 — Oren — Revised interim deck added next to the original (third and fourth reviewer-bot rounds)
- Oren ran the course reviewer bot twice more on the interim deck (both rounds: "Ready after minor revisions") and asked for the fixes in a **separate, revised deck**, keeping the original unchanged. `slides/interim/` now has two versions: original `interim_deck.html` / `interim.pdf` (untouched) and revised `interim_revised_deck.html` / `interim_revised.pdf` (16 pages, printed with headless Chrome; every slide ends above the footer). Full change list: `slides/interim/README.md`. `CLAUDE.md` (repo layout) points to it.
- Main changes: joint vs per-generator DictaBERT made explicit (slides 10–11 per-generator, 12–13 joint; the 36% Nemotron error rate on slide 13 is the joint model, per-generator 33%); no claims that a signal is absent; translation confound stated; 280 characters = requested limit; use case reframed as a multilingual-evaluation diagnostic; ΔAUC CIs and success breakdown; hypotheses H1–H5; observational titles on slides 12–13; Nguyen et al. 2026 on slide 5; confirmation-set freeze protocol and translation control on the plan slide.
- New length-only baseline (logistic regression on character length, same split and bootstrap; script not yet in `src/`): test AUC gpt-5-mini 0.501 [0.476, 0.528], Nemotron 0.598 [0.573, 0.623], joint 0.552 [0.533, 0.570]. DictaBERT minus length-only: gpt-5-mini +0.047 [+0.006, +0.086] p 0.023; Nemotron +0.017 [−0.004, +0.038] p 0.13. Shown on slide 9 of the revised deck.
- Open (see `docs/OPEN_QUESTIONS.md`): which deck to present; owners and dates of the two new plan rows; D-028 vs the per-generator main results. Not done yet: nonlinear length baseline, length-only script in `src/`, multiple seeds.

## 2026-12-06 — Ido — Interim deck exported to the repo
- `slides/interim/interim_deck.html`: the 16 slides of the interim deck artifact (version 1796307783-246e, https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb) in one standalone file; figures point to `visuals/result_figures/`; speaker notes are the hidden `<aside>` blocks.
- `slides/interim/interim.pdf`: 16 pages, 1920x1080, printed from that file with headless Chrome.
- Still to add: `interim.pptx`, downloaded from the artifact's export menu; the final upload after feedback is e9.

## 2026-12-03 — Ido — e7: second reviewer-bot round, length-matched AUC and near-duplicate check
- Ido ran the course reviewer bot again on the updated deck (https://chatgpt.com/share/6b1178d7-ae28-83ed-b35e-5715d8440a2c) and asked to apply the recommended items.
- New checks (pull request 19, branch `ido/e7-checks-2`, `results/metrics/e7_checks.md` sections 5 and 6): AUC with CI for all four models on test pairs whose E and H answers differ by at most 5, 10 or 20 characters. Every model is at 0.48–0.53; the only CI above 0.5 is gpt-5-mini DictaBERT at 20 characters, 0.55 [0.517, 0.585]. No model beats artifacts-only (smallest p 0.218). Dropping the 15 test prompts that have a near-duplicate train prompt (D-042) moves every AUC by at most 0.006 (Nemotron DictaBERT stays 0.615). Test pairs, reporting only (D-041).
- Deck changes: cover generators and an interim-finding line; Nguyen et al. 2026 as a related-work note; data slide says all answers are synthetic and gives E/H and split counts plus the near-duplicate check; baseline AUCs with CIs; DictaBERT setup on the results slide; length-check slide defines paired accuracy (not AUC) and reports the length-matched AUC; summary retitled "So far, the signal is mostly length"; references slide with dataset revisions, model IDs and the repo URL.
- Layout re-checked in the local preview: every edited slide ends above y 920.
- Open: a duplicate-aware split for the final runs (see `docs/OPEN_QUESTIONS.md`).

## 2026-12-03 — Ido — e7: reviewer-bot fixes applied to the interim deck
- At Ido's request, applied the recommended items from `docs/E7_BOT_REVIEW.md` to the interim deck (artifact https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb). Now 16 slides (15 presented + 1 backup).
- New checks on existing files (pull request 18, branch `ido/e7-checks`): `src/evaluation/e7_checks.py`, `results/metrics/e7_checks.md`. Key result: on test pairs of near-equal length (within 10 characters) per-generator DictaBERT is at chance: gpt-5-mini 0.51 [0.41, 0.60], Nemotron 0.45 [0.33, 0.57]. Nemotron is right 0.93 when H is longer and 0.19 when E is longer (a length rule); gpt-5-mini 0.65 / 0.64 either way (not a length rule). Joint DictaBERT error rate 40% gpt-5-mini, 36% Nemotron (short writing 49%). Data quality: no empty answers, no answer repeated across prompts, refusal-like answers rare in both conditions. AUC unchanged without prompts whose translation kept Latin words. Test pairs, reporting only (D-041).
- New slides: "Hold length equal and the signal is gone" (after results), "So far, detectable only through length" (summary before the plan), backup references slide with full author lists, venues and DOIs (checked on the paper pages; Valentini et al. is listed on arXiv as accepted to COLM 2026, still called a preprint).
- Changed slides: results title is now "DictaBERT does not beat surface features yet"; related-work title "An open gap: the prompt language of one answer" and last row "What we took"; project slide says the label is a prompt-construction condition (H = LLM translation) and not intent or authorship; changes slide credits the lecturer's feedback; data slide checks (duplicates, refusals, near-duplicates); baseline setup (C, TF-IDF settings, bootstrap over prompts); errors slide gives whole-test error rates and the translation check; plan rows marked Core / Optional, transfer in both directions, repo deliverables spelled out. Speaker notes updated with the details.
- Layout checked in a local preview at 1920x1080 with the deck fonts: every slide ends above the footer line (y 920). Not checked in the Slides viewer itself.
- Plan dates were not changed; moving f9 earlier is an open question for Oren.
- Next: Oren reviews the changed slides; timed rehearsal (rest of e7); PDF export for e9.

## 2026-12-03 — Ido — e7: reviewer bot run on the interim deck, triaged
- Ido ran the course "Midterm Report Reviewer Bot" on the 13-slide PDF. Verdict: "Significant revision required", keep the structure. Main point: the results show no signal beyond length (Nemotron DictaBERT vs artifacts +0.006, p 0.62), so the deck must say so plainly.
- Every bot point is triaged in `docs/E7_BOT_REVIEW.md`: already in the repo (surface it), slide wording only, small analysis before 12-09, final-phase work, or skip. Many "missing" items (bootstrap unit, configs, duplicates, task-level AUC) are already in the repo or speaker notes; the bot saw only the slides.
- Also in the file: 15 likely questions with short answers for the timed rehearsal.
- Not agreed with Oren yet; no slide changed. Next: Ido and Oren pick which items go into the deck before 2026-12-09.

## 2026-12-03 — Ido — e6: pipeline diagram; interim deck assembled
- Done by Ido at his request (the board lists e6 under Oren).
- Replaced the pipeline placeholder in the interim deck (artifact https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb) with a 6-step diagram and real counts from `data/README.md`: source prompts (8,130 in the pool), filter and sample (1,500), Claude translation (H), generation by gpt-5-mini and Nemotron (4 answers per prompt), cleaning and split by prompt (5,960 answers), judge (test AUC). Below it, one real output record from train (dolly-10277, E answer).
- The deck now has all 13 slides and no placeholders. Every slide fits above the footer at 1920x1080 (checked in a local preview).
- Still open: e7 bot review and timed rehearsal; PPT and PDF exports into `slides/` after feedback (e9).

## 2026-12-03 — Ido — e1/e2 merged into the interim deck (Part 2)
- Replaced the related-work placeholder in the interim deck (artifact https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb) with Oren's comparison table (`slides/interim/e2_related_work.html`, D-043, D-044).
- Same 3 papers, our project and the 8 guide columns, transposed to fit the deck (papers as columns, 24px minimum font) and shortened per cell. Full text stays in `docs/RELATED_WORK.md`; the gap paragraph and the Nguyen et al. 2026 spoken note moved to the speaker notes.
- Checked the "This project" column against the deck's results slide: gpt-5-mini 0.55, Nemotron 0.61, equal to the length baseline (0.609); counts match `data/README.md`.

## 2026-12-03 — Oren — e2: paper comparison table (interim slide 2)
- Built the comparison table from the agreed papers (D-043) in `docs/RELATED_WORK.md`, new section "Comparison table (e2)": Guo et al. 2025, Valentini et al. 2026 (marked as a preprint), Sun et al. 2025, and a last row for our project whose last cell says what we add (prompt language as the target, per answer, Hebrew, content and output language fixed, several generators against baselines).
- Columns: the 8 of the lecturer's midterm guide (title and year, research task, models or methods, datasets, evaluation metrics, main results, limitations, relationship to us). The board task listed 6; metrics and limitations were added to match the guide.
- Slide: `slides/interim/e2_related_work.html`, a standalone 1280x720 slide with a gap line, sources and speaker notes (Nguyen et al. 2026 as a spoken note only). Checked in a browser: the table and footer fit the slide. The interim deck (Ido's artifact) is private, so Oren's Claude could not edit it; the slide is in the repo for whoever assembles the deck (e6) to merge.
- Our row uses interim numbers from `data/README.md`, `results/metrics/d4_dictabert.md` and `results/metrics/d3_baselines.md`; update it if the results change before 2026-12-09.
- Ido confirmed the 8 columns on 2026-12-03 (D-044). Still open for Ido (`docs/OPEN_QUESTIONS.md`): Nguyen as a spoken note, and a check of the "This project" row when merging the slide.
- Next: Oren marks e2 done on the board; the slide goes into the deck in e6.

## 2026-12-03 — Oren — e1 done: 3 related papers agreed (D-043)
- Reviewed `docs/RELATED_WORK.md` (by Ido's Claude) against `docs/E1_RESEARCH_RUN.md`: all required sections and e2 fields are there. Opened 4 links (Guo, Valentini, output2prompt, Sun): titles, authors and venues match. Google Scholar counts re-checked for Guo (69), Sun (73) and Valentini (0): they match; OpenAlex counts for 5 papers are close.
- Oren and Ido agreed the final 3 (D-043): Guo et al. 2025 (ACL), Valentini et al. 2026 (preprint), Sun et al. 2025 (ICML). Sun replaces the proposed output2prompt in area 3. The selection rules are agreed too.
- Updated the status line of `docs/RELATED_WORK.md`; both related-work questions moved to Resolved in `docs/OPEN_QUESTIONS.md`.
- Next: e2 (Oren, due 2026-12-06) builds the comparison table from the blocks in `docs/RELATED_WORK.md`. Oren marks e1 done on the board.

## 2026-12-03 — Oren — d2 data diversity: duplicates, vocabulary, embedding picture (branch `oren/d2-diversity`)
- Part 2 of `notebooks/01_data_exploration.ipynb` (figures 7-10, each with a caption), helpers in `src/evaluation/diversity.py`, tests in `tests/test_diversity.py` (8 new tests pass; full suite 74 of 74 with `PYTHONUTF8=1`, without it one `test_generate.py` test fails on a Windows console encoding error). New figures: `visuals/result_figures/d2_near_duplicates.png`, `d2_vocabulary.png`, `d2_umap_condition.png`, `d2_umap_task_generator.png`.
- Embeddings: `intfloat/multilingual-e5-base` (not one of our judges), normalized, CPU, about 12 minutes for 5,960 answers; cached in `data/processed/d2/` (git-ignored). New requirements: `sentence-transformers`, `umap-learn`. Rule D-040: duplicate and leakage checks on both splits, every H vs E comparison on train only.
- Exact duplicates: no answer text is repeated across prompts. The only 17 identical groups (after removing punctuation) are H = E answers of one prompt.
- Near-duplicates: with this model two unrelated answers already have cosine about 0.82, H and E of one prompt about 0.95. At cosine >= 0.95, 98 (`gpt-5-mini`) and 76 (Nemotron) cross-prompt answer pairs (3.8% and 3.0% of answers); at >= 0.98 only 3 per generator. They come from paraphrased Dolly prompts (WWII dates, New England states, "tennis vs pickleball" three times), not from repetitive generation. 19 such prompt pairs fall on different sides of the c3 split (15 of 298 test prompts; 30 and 20 answer pairs). Not label leakage: both answers of a prompt stay on one side. Oren and Ido decided to keep the split and report it as a limitation (D-042; `data/README.md`, Limitations).
- Vocabulary (train, samples of 10,008 tokens): TTR H vs E `gpt-5-mini` 0.629 vs 0.631, Nemotron 0.608 vs 0.607; distinct-2 0.971-0.975; all intervals overlap. 98-99% of answers start with a different three-word opening; the most common openings are refusals, at most 4 times. No templates.
- Embedding picture (train): in UMAP, H and E are fully mixed for both generators; the map is shaped by task type and topic, not by generator or condition. Nearest-neighbour check (k = 10, same-prompt answers excluded): 50.9% (`gpt-5-mini`) and 50.8% (Nemotron) of neighbours share the condition, vs 50.0% under a within-prompt permutation (1,000 permutations, p <= 0.002): a faint but non-random grouping, in line with the weak d3 baselines.
- Next: open the pull request for `oren/d2-diversity`; figures and captions feed the interim data slide (e4).

## 2026-12-03 — Ido — e5: completion plan slide (interim deck, Part 6)
- Replaced the plan placeholder in the interim deck (artifact https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb) with a 7-row table: task and scope, owner, due date, expected output, risk and fallback.
- Rows follow `docs/ROADMAP.md` dates (f1–f10, g, h); no dates changed. Rows tied to current evidence: length-matched test (f9) from the length cue in EDA, successes and errors; detectability score with CI per generator because gpt-5-mini is near chance.
- Last row: final presentation (2027-01-13) and repository submission (2027-01-27), as the guide requires.
- Remaining deck placeholders: related work (e1/e2, Oren) and pipeline (e6, Oren).

## 2026-12-03 — Ido — e1 related-work research for Oren (`docs/RELATED_WORK.md`)
- Done by Ido's Claude for Oren's task e1, following `docs/E1_RESEARCH_RUN.md`. e1 stays Oren's and is not marked done.
- Checked all 9 starting candidates from the proposal deck (appendix E3): all exist. Corrections: Guo et al. is ACL 2025 (not 2024), Sun et al. is ICML 2025; Valentini et al. 2026 and Nguyen et al. 2026 are preprints with 0 citations.
- Searched Google Scholar (20 queries over the 3 areas, plus one exact-title query per candidate) and opened every paper page; 24 papers in the long lists. All citation counts are from Google Scholar, checked 2026-12-03 (no CAPTCHA); Semantic Scholar's API was rate-limited and not used.
- Proposed (by the draft selection rules, not agreed): area 1 Guo et al. 2025 (ACL; runner-up Nguyen et al. 2026, or Enomoto et al. 2025 if peer review is preferred); area 2 Valentini et al. 2026 (preprint; runner-up Li et al. 2025, ACL); area 3 Zhang, Morris & Shmatikov 2024 (output2prompt, EMNLP; runner-up Sun et al. 2025, ICML). Each has a block with the fields the e2 table needs (task, models, data, metrics, results, limitations, relation to us).
- Gap from the deck (appendix E1) still holds; two refinements written in `docs/RELATED_WORK.md` (prompt content leaks into outputs per output2prompt; Nguyen et al.'s large length effects vs our null `gpt-5-mini` result).
- No Scholar count needs a hand check; a few dates and details are marked "not checked" in the file.
- Next: Oren reviews `docs/RELATED_WORK.md`, agrees the 3 papers with Ido and closes e1; then e2.

## 2026-12-03 — Ido — e4 finished: successes slide, visual check, results figure in the repo (pull request 17)
- New slide "Where the judge is right, it is mostly length": two of the joint DictaBERT's most confident correct test pairs (`dolly-5185` Nemotron, `dolly-5759` gpt-5-mini). Among the 30 most confident correct pairs per generator, the H answer is the longer one in 29 of 30 (Nemotron) and 21 of 30 (gpt-5-mini); 365 of 596 test pairs are ranked correctly. So successes and errors tell one story: the judge mostly reads length. Test pairs, for reporting only (D-041). This closes the guide's "representative successes" gap.
- Visual check of all filled slides (local preview with the deck's fonts): the "what changed" table ran 65 px past the bottom margin (column widths fixed); year ranges in Hebrew answers displayed reversed in right-to-left text (fixed with left-to-right spans); Hebrew openers inside English text were jumbled (fixed). All slides now end above the footer.
- Results figure moved into the repo: `src/evaluation/interim_figures.py` writes `visuals/result_figures/d4_auc_by_method.png` from `d3_baselines.json` and `d4_dictabert.json`, in the same layout as `pilot_auc_by_method.png`; test `tests/test_interim_figures.py`; 68 of 68 tests pass. Branch `ido/e4-results-figure`, pull request 17. The deck now uses this figure (per generator; the joint numbers are in the speaker notes).
- e4 is ready to be marked done on the board.

## 2026-12-03 — Ido — e4: data and results slides in the interim deck
- Filled six slides in the interim deck (https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb), numbers taken from the repo files: dataset (`data/README.md`, `data/processed/c3/summary.json`, `d1_counts.png`), two EDA slides (`d1_length_paired_diff.png`, `d1_single_feature_auc.png`, each with its reading and what it changes), baselines (`d3_baselines.md`), first results (`d4_dictabert.md`) and errors (`d5_error_groups.md`).
- New figure for the results slide: test AUC with 95% CI for the three d3 baselines and d4 DictaBERT, per generator and joint, with the 0.60 threshold. It was made from the two results files by a small script outside the repo; not yet in `visuals/result_figures/`.
- Message of the slides: DictaBERT is best everywhere but only by a small margin; for Nemotron it equals the artifacts-only baseline (length); for gpt-5-mini the signal is weak but above chance; the success rule is not met yet; the main error cause is length.
- Gap against the midterm guide: Part 5 asks for representative successes as well as failures; only failures are shown so far.
- Installed `matplotlib` (already in `requirements.txt`) into Ido's `.venv`.

## 2026-12-03 — Ido — Interim deck started: skeleton and Part 1 slides (e3)
- New Claude Slides deck for the interim presentation: https://claude.ai/artifact/5yA7awQstw57LHKV2stSGb (private to Ido until shared; same fonts and colors as the proposal deck).
- Structure follows the lecturer's midterm guide (https://www.apartsin.com/teaching/guides/midterm-presentation.html), six parts in order: project review, previous work, dataset and EDA, baseline, initial results and error analysis, completion plan.
- Filled (e3, done by Ido although the board lists Oren): cover (c3 counts), "Detecting the prompt language from the answer" (use case, task, contribution, evaluation, with a real train pair, `dolly-10277`, gpt-5-mini), and "Six changes since the proposal, and why" (direction, task types, generators, translator, judge, data size; D-012/D-017, D-035, D-031, D-026, D-028, D-034).
- Placeholder slides, each naming its task, owner, what the guide asks and the source files: pipeline (e6), related work (e1, e2), dataset, EDA, baseline, results, errors (e4), plan (e5).
- To check: Oren confirms that the "Planned" column matches the proposal as presented. Still missing: the 3-paper table, a pipeline diagram and a d3 vs d4 results figure.
- Next: e4 (data and results slides) from the d1, d3, d4 and d5 outputs.

## 2026-12-03 — Oren — e1 related-work research handed to Ido's Claude (`docs/E1_RESEARCH_RUN.md`)
- Checked what exists: the proposal deck (appendices E1 to E3) already lists 9 papers in the three areas, but their citation counts were never checked on Google Scholar.
- Wrote `docs/E1_RESEARCH_RUN.md`, a self-contained prompt for Ido's Claude (Ido has more Claude usage left): verify the 9 papers, search for better ones, check citation counts, and propose one paper per area plus a runner-up in a new `docs/RELATED_WORK.md`, with the fields the e2 comparison table needs.
- The selection rules in that page (prefer 2025 to 2026; a 2024 paper only if foundational and highly cited; record which models each paper tested) are a proposal by Oren's Claude, not agreed yet.
- e1 stays Oren's: Oren reviews the result, agrees the final 3 papers with Ido and closes e1 on the board.

## 2026-12-03 — Ido — d5 first pass: 30 errors grouped by cause (branch `ido/d5-errors`)
- New script `src/evaluation/error_sample.py` (`python -m src.evaluation.error_sample --out results/metrics/d5_error_sample`), test `tests/test_error_sample.py`. Error = paired error of the d4 joint DictaBERT model on test (the H answer scores higher P(en_suffix) than the E answer of the same prompt and generator): 228 of 596 pairs. Sample: the 5 most confident per generator x task type, 30 in all.
- Ido and Claude read all 30 (both prompts, both answers) and gave each one main cause, in `results/metrics/d5_error_groups.md`: length or format inversion 13 (E answer longer or more list-like), near-identical pair with no visible cue 10, content divergence not tied to prompt language 4 (refusal, unknown entity, different picks), translation side effect 3 (Latin text kept in the Hebrew prompt, untranslatable task).
- Check on all test pairs: the joint model's errors on `gpt-5-mini` have the E answer longer in 68% vs 37% of its correct pairs, while the `gpt-5-mini`-only model shows no such gap (48% vs 50%). So the joint model applies Nemotron's real "H is longer" cue to `gpt-5-mini`, where it does not hold (d1). Latin letters are not the cue: in 4 errors the E answer has far more Latin letters and still loses.
- Implications: report per-generator models next to the joint one; the length-controlled analysis planned for f tasks is needed. These are test errors, for reporting only.
- Ido and Oren reviewed all 30 pairs (review page shared from Claude) and agreed with the groups and the reporting-only rule (D-041). d5 done.
- Next: the table and 2-3 examples feed the interim error slide (e-tasks).

## 2026-12-03 — Ido — d4 first DictaBERT run on the c3 split (branch `ido/d4-dictabert`)
- New script `src/training/bert_c3.py` (`python -m src.training.bert_c3 --out results/metrics/d4_dictabert`), reusing the fine-tuning loop of `src/training/bert_cv.py`. Same protocol as d3: one fit on all of train, scored once on test; one model per generator plus one joint model; the joint model is also scored on each generator's test subset (D-028). Each model is compared with the d3 baselines on the same answers by paired bootstrap over prompts. No train CV (left for f1). Test: `tests/test_bert_c3.py`.
- Run on Colab (T4) with the new `notebooks/03_dictabert_d4_colab.ipynb`: about 10 minutes in all (164 s, 148 s, 273 s per model). Settings: `dicta-il/dictabert`, 3 epochs, lr 2e-5, batch 16, max length 128 (0.1% of answers truncated; median 41 tokens), seed 20261202, one seed only.
- Test AUC [95% CI] | paired accuracy: `gpt-5-mini` 0.548 [0.518, 0.579] | 0.599; Nemotron 0.615 [0.585, 0.645] | 0.671; joint model on all test 0.584 [0.560, 0.608] | 0.615. Joint model per generator (the D-028 detectability numbers): `gpt-5-mini` 0.555 [0.522, 0.587], Nemotron 0.610 [0.576, 0.641].
- BERT vs d3 baselines (AUC difference, paired bootstrap): `gpt-5-mini` no difference from any baseline (all CIs include 0). Nemotron: equal to artifacts-only (+0.006, p 0.62), above TF-IDF char (+0.042, p 0.014) and word (+0.069, p < 0.001). Joint: above artifacts (+0.024, p 0.022), TF-IDF char (+0.032, p 0.014) and word (+0.069, p < 0.001).
- Reading: BERT is the best single model so far, but by a small margin. For Nemotron it finds no more than length and Latin-character features do, which supports "the Nemotron signal is mostly surface features" (d3). For `gpt-5-mini` the signal is weak but now above chance (pilot BERT CI included 0.5). Of the 15 comparisons only those against TF-IDF word survive a Bonferroni correction (p < 0.0033); the rest are suggestive. By task type, short writing is the hardest for every model (CIs include or touch 0.5); brainstorm and open QA carry the signal.
- Output: `results/metrics/d4_dictabert.{json,md}`, test scores in `results/predictions/d4_dictabert_*_test.jsonl`.
- Next: d5 (read 30 errors and group them by cause); f1 (full DictaBERT training with tuning and repeated seeds).

## 2026-12-03 — Oren — d1 data exploration: counts, lengths, H vs E differences (branch `oren/d1-eda`)
- New notebook `notebooks/01_data_exploration.ipynb` with helpers in `src/evaluation/eda.py` and tests in `tests/test_eda.py` (5 new tests pass; the full suite passes except one `test_generate.py` test that needs the `openai` package, missing in Oren's local environment). Six figures, each with a one-sentence caption in the notebook: `visuals/result_figures/d1_counts.png`, `d1_length_hist.png`, `d1_length_paired_diff.png`, `d1_english_words.png`, `d1_openers_format.png`, `d1_single_feature_auc.png`.
- Rule used: counts and leakage checks on both splits; every H vs E comparison on the train split only (1,192 prompts), so the test set does not shape feature choices. Agreed by Oren and Ido (D-040).
- Sanity and leakage: no missing, empty or no-Hebrew answers; 4 answers per prompt; no prompt or answer text shared between train and test. 14 prompts got the identical answer under H and E from the same generator (short factual answers); no answer text is shared between prompts.
- `gpt-5-mini`: no surface difference between H and E. Mean length 150 vs 150 characters (paired difference +0.1, 95% CI [-1.9, 2.1]); every surface feature alone gives AUC 0.50-0.51.
- Nemotron: answers to Hebrew prompts are longer, 165 vs 147 characters (E - H = -17.6 [-20.0, -15.4], p < 1e-10 in every task type), with more line breaks and numbered lists (13.1% vs 9.7%). Length alone separates the labels at AUC 0.58, below the 0.60 success threshold.
- Fixed openers ("הנה", "להלן", "בטח", ...) are rare: `gpt-5-mini` 12 H vs 5 E, Nemotron 2 vs 0, out of 1,192 each. English (Latin-script) words appear in about 30% (`gpt-5-mini`) and 20% (Nemotron) of answers, almost equally in H and E. Neither is a usable shortcut.
- Implication: Nemotron results must be reported next to a length-only baseline (d3); for `gpt-5-mini` a signal cannot come from these simple features.
- d1 done (Oren reviewed the notebook on 2026-12-03). Next: open the pull request for `oren/d1-eda`; d2 (diversity) as a second part of the same notebook; figures feed the interim data slide (e4).

## 2026-12-03 — Ido — Fix: paired accuracy on pooled (joint) results (branch `ido/d3-baselines`)
- Bug in `pilot_analysis.auc_with_ci`: pairs were keyed by prompt id only, so on pooled rows (both generators) one generator's scores overwrote the other's and pairs could mix generators. Now keyed by (generator, prompt id). Per-generator results, AUCs and CIs were not affected. Regression test in `tests/test_pilot_analysis.py`.
- Rerun (same seeds, AUCs unchanged): `d3_baselines`, `b5_pilot`, `b5_long`, `b5_ablation`, `b5_ablation_hebrew_only`. The BERT joint rows (`b5_bert`, `b5_long_bert`) were recomputed from the saved out-of-fold predictions, no retraining.
- Joint paired accuracy, old to new: d3 test artifacts 0.674 to 0.581, TF-IDF char 0.577 to 0.565, word 0.547 to 0.524; `b5_bert` 0.617 to 0.572; `b5_long_bert` 0.660 to 0.595; `b5_pilot` artifacts 0.732 to 0.637. No numbers in `docs/` quoted the old joint paired accuracies.

## 2026-12-03 — Ido — d3 baselines run on the c3 split (branch `ido/d3-baselines`)
- New script `src/evaluation/baselines.py` (`python -m src.evaluation.baselines --out results/metrics/d3_baselines`), reusing the pilot models from `src/evaluation/pilot_analysis.py`: artifacts-only LR, TF-IDF char n-grams + LR, TF-IDF word n-grams + LR. Per generator and pooled (`joint`).
- Protocol (D-038): grouped CV on train with the fixed c3 `fold` column, then one fit on all of train scored once on the test set. Runtime about 2 minutes on a Mac, CPU only, no API calls.
- Test AUC [95% CI]: `gpt-5-mini` artifacts 0.534 [0.505, 0.563], TF-IDF char 0.542 [0.509, 0.574]; Nemotron artifacts 0.609 [0.581, 0.636], TF-IDF char 0.573 [0.538, 0.605]; joint artifacts 0.560 [0.539, 0.580], TF-IDF char 0.552 [0.529, 0.575]. Word n-grams are weakest (0.51-0.55).
- Model comparisons on test: paired bootstrap over prompts of the AUC difference (95% CI, two-sided p), in the same report. Nemotron: artifacts minus TF-IDF char +0.036 [+0.003, +0.075], p 0.039; artifacts minus TF-IDF word +0.063 [+0.023, +0.104], p 0.001. `gpt-5-mini`: no pair differs (all CIs include 0). Joint: both artifacts and TF-IDF char beat TF-IDF word (p 0.003, 0.002); artifacts vs TF-IDF char +0.008, p 0.55.
- Reading: the signal is weak but above chance for every model except TF-IDF word (its CI includes 0.5 for `gpt-5-mini` and joint). Nemotron is more detectable than `gpt-5-mini` (artifacts CIs do not overlap). For Nemotron the artifacts-only model is at least as good as TF-IDF char; the edge (p 0.039) is borderline and would not survive a correction over the 9 comparisons, so read it as "surface features carry most of the Nemotron signal", not as a firm win.
- Output: `results/metrics/d3_baselines.{json,md}` (incl. test AUC by task type), test scores in `results/predictions/d3_baselines_*_test.jsonl`. Test: `tests/test_baselines.py`.
- Next: d4 (first DictaBERT run) against these numbers.

## 2026-12-03 — Oren — Licenses decided (D-039): MIT for code, per-source licenses for data
- Oren and Ido decided together (D-039): code under MIT (new `LICENSE` in the repo root); data licensed per record by the source of its prompt: Dolly records CC BY-SA 4.0 (3,840 answers, 960 prompts), No Robots records CC BY-NC 4.0 (2,120 answers, 530 prompts). Generated answers stay subject to the generator services' terms (notice in `data/README.md`).
- The earlier idea of one CC BY-NC-SA 4.0 license for all the data was dropped: Dolly's ShareAlike license does not allow adding a non-commercial restriction.
- Updated `data/README.md` (license section), `CLAUDE.md` (repo layout line), and moved both license questions to Resolved in `docs/OPEN_QUESTIONS.md`.

## 2026-12-03 — Oren — c4 dataset description written (`data/README.md`)
- New `data/README.md`: a dataset card for the c3 data. It covers the label definitions, sources with pinned revisions and licenses, how the data was built (b1, c1, c2, c3), the generators and settings hashes, what was dropped, sizes (prompts per task type, source and split; answers per split, generator and label; folds; answer lengths), the record format, quality checks, the pilot development set, limitations, how to reproduce, and citations.
- Licenses checked on the Hugging Face Hub: Dolly CC BY-SA 3.0, No Robots CC BY-NC 4.0. These were not recorded in the repo before. The license for our derived data (translations and answers) is not decided and is now an open question.
- Numbers were computed from `data/processed/c3/` and match `summary.json` and Ido's c3 entry. Checked on the final files: no prompt in both train and test, 4 answers per prompt, no pilot prompt included.
- Next: Oren talks with Ido about the data license question. The card feeds the interim data slide (e4) and README part 1 (h2).

## 2026-12-03 — Ido — c3 clean and split done (branch `ido/c3-clean-split`)
- Ido and Oren decided the c3 rules together: D-036 (drop the two prompts with no Nemotron answer), D-037 (drop every prompt with a no-Hebrew answer, all four answers; keep answers over 280 characters), D-038 (20% test by prompt id, stratified by task type; grouped 5-fold CV on train only).
- New script `src/data/clean_split.py` (`python -m src.data.clean_split`, seed 20261203), test `tests/test_clean_split.py`; all 56 tests pass.
- Dropped 10 prompts: 2 missing an answer (`dolly-1070`, `no_robots-f93c47…`) and 8 with a no-Hebrew answer (the 13 flagged answers fall in 8 prompts). Full list in `data/processed/c3/summary.json`.
- Result: 1,490 prompts, 5,960 answers. Train 1,192 prompts (4,768 answers; folds of 237-240 prompts, stored in the `fold` field), test 298 prompts (1,192 answers; 596 per generator). Per task type in test: 100 open QA, 99 brainstorm, 99 short writing. Both labels are balanced by design (every prompt has both conditions).
- Output: `data/processed/c3/train.jsonl`, `test.jsonl`, `summary.json` (slim records: ids, task type, condition/label, generator, prompt, response, checks, split, fold).
- Next: c4 (dataset description, Oren) and d1-d3 can start from these files.

## 2026-12-03 — Ido — c2 generation done: 5,997 of 6,000 answers (branch `ido/c2-generation`)
- Ido ran the rest of c2 on his Mac (run name `c2_main`, `data/processed/c2_inputs.jsonl`, 1,500 prompts x 2 conditions x 2 generators), one terminal per generator, from 2026-12-02 17:10 to 2026-12-03 about 07:20 UTC. Claude checked the outputs.
- `gpt-5-mini`: 3,000 of 3,000 ok (2,998 on the first attempt; 2 retried after `content_filter`), all `finish_reason: stop`, served `gpt-5-mini-2025-08-07`, settings hash `5718bb7cd46175a1` (same as the pilot). About 40 calls per minute; done in about 1.5 hours.
- Nemotron: 2,997 of 3,000 ok, all `stop`, served `private/nvidia/nemotron-3.5-super-120b-a12b`, settings hash `59f16a4365063205` (same as the pilot). NVIDIA's free endpoint returned HTTP 429 to most calls after the first few minutes (3,485 rejected attempts; no `retry-after` header; single test calls were rejected too, so the limit is on NVIDIA's side). Lowering to 2 workers did not raise throughput (about 4 answers per minute either way); a 10-minute pause helped only briefly. Ran in a loop that re-runs failed samples (`--workers 2`), 4 passes in all, about 14 hours. Worker and rate settings are not part of the settings hash, so all answers share one setting. The file keeps every failed record (3,589 lines for 3,000 samples).
- Empty responses: Nemotron sometimes spends all 4,096 tokens on reasoning and returns no text (219 attempts, about 3% of non-429 attempts; most succeeded on a retry; `dolly-280` succeeded after 4 passes). Three samples failed in every pass (12 attempts each), from two prompts that cannot be answered in 280 characters: `dolly-1070` (the 50 US states in order; English-prompt condition missing) and `no_robots-f93c47…` (20 curly-coated dog breeds, numbered; both conditions missing). Proposed: drop both prompts from all conditions and both generators in c3 (open question).
- Flags for c3 (not fixed here): over 280 characters `gpt-5-mini` 26, Nemotron 34; no Hebrew `gpt-5-mini` 10, Nemotron 3 (2 of them are emoji-only answers to a prompt that asks for a story in emoji).
- Mean length, Hebrew vs English prompt: `gpt-5-mini` open QA 143 vs 138, brainstorm 153 vs 155, short writing 155 vs 158; Nemotron 151 vs 130, 171 vs 150, 174 vs 161. Same picture as the pilot: Nemotron answers to Hebrew prompts are longer.
- Committed to `ido/c2-generation`: `data/raw/generations/c2_main/` and `data/processed/c2_inputs.jsonl`.
- Next: merge the branch; c3 (clean and split) after the two questions are answered.

## 2026-12-02 — Oren — c1 translation hand check: 30 of 30 good
- Oren checked by hand the 30 `check_1` c1 translations (D-035; 10 per task type). He used the same process as in b3: he saw only the English and the Hebrew, without the automatic flags or Claude's notes, and wrote "good" or a comment for each row. Claude copied the verdicts into `data/samples/c1_review_check_1.csv`.
- Result: 30 of 30 good (open QA 10, brainstorm 10, short writing 10). No issue repeats, so no translation needs to be redone. Summary: `results/metrics/c1_translation_review.md`.
- Next: c1's hand check is complete; c2 goes on with the existing translations.

## 2026-12-02 — Ido (with Oren) — c1 done; c2 batch 1 checked; full c2 run overnight
- Ido and Oren worked on this together; Oren agrees with everything in this session's entries (c1 settings D-035, the pilot summary, the merges and the c2 plan), as stated by Ido.
- Merged pull request 8 (`ido/c1-prompt-list`: c1 sampling code, 1,500 prompts and translations) and pull request 9 (pilot figures) into `main`. c1 marked done on the board and in this file's roadmap mirror; b3 and b4, done on the board earlier, are now marked done here too.
- c2: `build-inputs` wrote `data/processed/c2_inputs.jsonl` (1,500 prompts, 0 skipped); the dry run builds 3,000 prompts per generator with the D-024 wording.
- c2 batch 1 (`--limit 50`, run name `c2_main`, both generators, 200 calls), checked by Claude: 200 of 200 ok on the first attempt, no errors, all `finish_reason: stop`; served models `private/nvidia/nemotron-3.5-super-120b-a12b` and `gpt-5-mini-2025-08-07`; settings hashes equal to the pilot's (`59f16a4365063205`, `5718bb7cd46175a1`); no answer without Hebrew and none over 280 characters. Mean length H vs E: Nemotron 157 vs 139, `gpt-5-mini` 136 vs 135 (these 50 prompts are all open QA). Nemotron ran at about 20 calls per minute, below the planned 40.
- Next: Ido runs the rest of c2 overnight (two terminals, one per generator; about 2.5 hours for Nemotron). Then Claude checks and commits the outputs and `c2_inputs.jsonl`. Oren fills in the c1 hand-check sheet (`data/samples/c1_review_check_1.csv`).

## 2026-12-02 — Ido — c1 translated: 1,500 of 1,500 ok (pull request 8)
- Ido ran the translation on his Claude plan (`--sample data/processed/c1_prompts_en.jsonl`): 1,500 of 1,500 `status: ok` on the first attempt, all `claude-opus-5-5`, Claude Code 2.1.316, settings hash `48e11770e2ce071c` (the same as b3). About 45 minutes of call time.
- Claude read every prompt flagged `too_long`, `added_line_breaks` or `mostly_latin` (18). 16 are fine (names and terms kept in English, as the rules say). 2 were broken and were translated again with `--redo` and the same settings: `no_robots-ac8d9905…` (Claude's reasoning and two versions in the output) and `no_robots-a4c21bbc…` (a stray `##` line). Both are clean now; the records keep the reason.
- Automatic flags after the redo: `latin_text` 172, `question_mark_changed` 51, `missing_number` 48, `mostly_latin` 14, `too_long` 2.
- Committed to `ido/c1-prompt-list`: `data/processed/c1_translations.jsonl` and the empty hand-check sheet `data/samples/c1_review_check_1.csv` (30 prompts, 10 per task type, drawn before translation).
- Next: Oren fills in the hand-check sheet; c2 generation starts in parallel (Nemotron first, because its free endpoint may close).

## 2026-12-02 — Ido — Pilot summary written (docs/PILOT_SUMMARY.md; figures in pull request 9)
- `docs/PILOT_SUMMARY.md` summarizes the whole pilot (b1 to b8) following the lecturer's midterm guide (initial results in captioned tables and figures, failed attempts shown, errors and limits stated): setup, data quality, the main pilot, the H- ablation, the 500-character pilot, per task type, transfer, failed attempts, limits and what carries over to the full data.
- Three figures (`src/evaluation/pilot_figures.py`, branch `ido/pilot-summary`, pull request 9): AUC per method, AUC across pilot settings, paired length difference. `matplotlib` added to `requirements.txt`. The figure links in the summary work once pull request 9 is merged.
- Checked while writing: no pilot answer mentions the answer language; 8 answers open with "הנה ..." (6 to Hebrew prompts).
- Next: c1 translation (running on Ido's Mac), then c2.

## 2026-12-02 — Ido — c1 list sampled (pull request 8); gpt-5-mini auto-upgrade off
- Turned off automatic model version upgrades on Ido's `gpt-5-mini` deployment in Foundry (version upgrade policy `NoAutoUpgrade`, version 2025-08-07). The deployment limits are 100,000 tokens and 100 requests per minute.
- Branch `ido/c1-prompt-list`, pull request 8: `python -m src.data.translation_sample --stage c1` samples 1,500 prompts (D-035; seed 20261202): 500 per task type, from 5,000 open QA, 1,492 brainstorm and 1,017 short-writing eligible prompts; none of the 200 pilot prompts. Sources: brainstorm 454 Dolly / 46 no_robots, open QA 407 / 93, short writing 104 / 396. 30 prompts are in the hand-check group `check_1`. `translate_prompts.py` takes `--sample`. 54 of 54 tests pass.
- Next: Ido translates the 1,500 prompts on his Claude plan (about 1.5 hours at the b3 rate), hand check of 30, then c2.

## 2026-12-02 — Ido — PR 7 merged; c1 decisions (D-035); open questions cleaned up
- Merged pull request 7 (`ido/b5-pilot`) into `main` after 53 of 53 tests passed.
- Ido and Oren decided the final prompt list (D-035): 1,500 new prompts, 500 per task type, same filters as the pilot, pilot prompts excluded; classification rejected (D-025).
- Oren confirmed D-017/D-018 (task split), D-032, D-033 and the b4 generation settings; Ido confirmed the masculine form of address and reported that the lecturer is fine with D-024. Settled questions moved to Resolved in `docs/OPEN_QUESTIONS.md`.
- Next: build and translate the c1 list (branch `ido/c1-prompt-list`), then c2.

## 2026-12-02 — Ido — Long-answer pilot (500 characters, D-033; pull request 7)
- 100 balanced prompts x 2 conditions x 2 generators, 400 of 400 ok, no truncation; 3 Nemotron answers over 500 characters. Results: `results/metrics/b5_long.md`, `results/metrics/b5_long_bert.md` (DictaBERT, max length 256, batch 8; `bert_cv.py` now frees GPU memory between folds after an MPS out-of-memory error).
- `gpt-5-mini` did not use the extra room: mean 193 (Hebrew prompt) vs 182 (English prompt) characters, up from about 155 at 280; small length gap (p = 0.03). AUC: artifacts 0.50, TF-IDF characters 0.56 [0.50, 0.62], TF-IDF words 0.54, DictaBERT 0.51 [0.47, 0.54].
- Nemotron: 275 vs 228 characters (p < 1e-7). AUC: artifacts 0.62 [0.57, 0.66], TF-IDF characters 0.57, DictaBERT 0.54 [0.50, 0.58].
- Transfer: TF-IDF words trained on Nemotron and tested on `gpt-5-mini` reached 0.59 [0.53, 0.67]; with 100 prompts and many comparisons this may be chance; to be checked on the full data.
- Reading: longer limits do not create a clear text signal beyond length; the picture is the same as in the 280-character pilot.

## 2026-12-02 — Ido — b5 follow-up: ablation and first DictaBERT run (pull request 7)
- Ablation H- (Hebrew prompt without "ענה בעברית", D-022 form), 200 prompts x 2 generators, 400 of 400 ok; run with the new `--conditions he_prompt_no_lang` option. Compared with the pilot's English-prompt answers (`results/metrics/b5_ablation.md`).
  - `gpt-5-mini`: still no signal (all AUCs 0.49-0.51); answers stay in Hebrew (2 of 200 without Hebrew).
  - Nemotron: 46 of 200 answers to the Hebrew prompt were in English when the prompt did not say "answer in Hebrew" (22 of them brainstorm). This drives the higher AUC (artifacts-only 0.666). With `--hebrew-only` (152 prompts left), the result is back to the pilot level: artifacts-only 0.598, TF-IDF 0.50, i.e. length only (`results/metrics/b5_ablation_hebrew_only.md`).
- DictaBERT judge (`src/training/bert_cv.py`, `dicta-il/dictabert`, 3 epochs, 5 folds grouped by prompt id, on Ido's Mac with MPS, about 25 minutes): `gpt-5-mini` 0.513 [0.489, 0.536], Nemotron 0.557 [0.526, 0.591], joint 0.548 [0.526, 0.569] (`results/metrics/b5_bert.md`). For Nemotron the BERT score correlates with answer length (Spearman -0.39), so it mostly learns length; it does not beat the artifacts-only baseline (0.595).
- Reading: on 200 prompts, no method finds a prompt-language signal in `gpt-5-mini` answers; for Nemotron the only signal is length (and, without the language instruction, the choice of answer language). None passes the success rule of the proposal deck.
- Next (b6, both): decide how to continue (open question).

## 2026-12-02 — Ido — b5 pilot run and first analysis (pull request 7)
- Ido ran the pilot on his Mac (D-032): 200 b3 prompts x 2 conditions x 2 generators, 800 of 800 answers ok on the first or a retried attempt; `gpt-5-mini` served `gpt-5-mini-2025-08-07`, Nemotron served `private/nvidia/nemotron-3.5-super-120b-a12b`.
- New `src/evaluation/pilot_analysis.py` (grouped 5-fold CV by prompt id, bootstrap CI over prompts, paired accuracy, Wilcoxon tests, transfer). Results in `results/metrics/b5_pilot.md` on branch `ido/b5-pilot` (pull request 7).
- Data quality: no Hebrew in 3 of 400 `gpt-5-mini` answers and 0 of 400 Nemotron answers; over 280 characters in 5 and 5.
- `gpt-5-mini`: no signal. Lengths match (156 vs 153 characters, p = 0.5); AUC 0.51 for artifacts-only, TF-IDF characters and TF-IDF words (all CIs include 0.5).
- Nemotron: answers to Hebrew prompts are longer (174 vs 150 characters, p < 1e-13). Artifacts-only AUC 0.595 [0.565, 0.627], paired accuracy 0.71; TF-IDF models about 0.53. So the only clear signal is length.
- Joint and transfer: all AUCs between 0.50 and 0.56.
- Against the success rule in the proposal deck (AUC at least 0.60 with CI above 0.5, and a gain of at least 0.05 over the artifacts baseline), no model passes yet. TF-IDF on 400 short answers is a weak learner; the fine-tuned BERT judge and the full data (c2) are still to come.
- Next (b6, both): decide whether to scale up as planned, change the setup (for example longer answers, other task types, or the ablation), or report a mostly null result.

## 2026-12-02 — Ido — PR for b7 opened; pilot ready on both generators (D-032)
- Opened pull request 6 (`ido/b7-smoke-generators`, D-031 code). A trial merge of `main` + pull request 5 (b3) + pull request 6 had no conflicts, and 49 of 49 tests passed. Ido merged both on GitHub the same day (5, then 6); 49 of 49 tests pass on `main`.
- Checked the pilot inputs: `build-inputs` joins the b3 sample and translations into 200 prompts (67 open QA, 67 brainstorm, 66 short writing), 0 skipped; a dry run builds 400 prompts per generator with the D-024 wording.
- Ido decided to run the pilot on both generators (D-032, Oren to confirm). Command: `python -m src.data.generate run --inputs data/processed/b5_pilot_inputs.jsonl --run-name b5_pilot --generators gpt-5-mini,nemotron`.
- Next: run b5, analyse.

## 2026-12-02 — Oren — b3 pull request opened (task b3)
- Merged `main` into `oren/b3-translation` (no conflicts; GitHub had reported a conflict because the branches had two merge bases). 46 of 46 tests pass on the result.
- Opened pull request 5 (https://github.com/idobrenerm-gif/hebrew-prompt-language-detection/pull/5) from Oren's GitHub account. It adds 18 files: the sample, the translations, the code, the hand check and the trial logs.
- While the description was typed, GitHub keyboard shortcuts opened the Copilot page by mistake. Checked: no Copilot chat, pull request, issue or branch was created. The description was then filled in directly.
- Next: Ido approves the merge; then mark b3 done on the board.

## 2026-12-02 — Ido — b7 done: Nemotron 3.5 Super is generator 2 (D-031)
- Smoke-tested 20 free candidate generators (10 b2 prompts x 2 conditions, D-024 wording) on NVIDIA build.nvidia.com, Cloudflare Workers AI, Groq and AI Studio; outputs and code on branch `ido/b7-smoke-generators` (OpenAI-compatible provider, `src/utils/list_models.py`, `src/utils/ping_models.py`). Summary of results and rejections in D-031.
- Ido and Oren decided together: two generators, `gpt-5-mini` and Nemotron 3.5 Super; no third generator (D-031). `nemotron` is enabled and pinned in the branch config (4 workers).
- New keys in `.env.example` (each of us opens our own; free, no card): `NVIDIA_API_KEY` (needs SMS verification), `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN`, `GROQ_API_KEY`, `MISTRAL_API_KEY`, `GITHUB_MODELS_TOKEN` (the last three are no longer needed).
- Board: b7 and b8 done; c2 now says two models. f5 (transfer across generators) is now gpt-5-mini <-> Nemotron.
- Next: merge `ido/b7-smoke-generators` (PR), then b5 pilot with `gpt-5-mini`, then c2.

## 2026-12-02 — Oren — b3 translations final: 28 of 30 good; one prompt translated again (task b3)
- Oren changed row 3 (Nationwide) to good: it is a company, so keeping the name in English follows the rule. Final hand check: 28 of 30 good. The 2 issues: a transliterated place name (East County, row 13) and a word choice (row 29).
- Name rule not changed. In the other three place names in the 200, the descriptive part was translated, so East County looks like a single case, and a change would mean translating all 200 again. It is recorded as a known issue.
- `dolly-4926` (English note before the translation) was translated again on Oren's plan with the same settings, using a new `--redo` option that keeps the old translation and the reason in the record. The new translation has no flags. No other record changed. 25 of 25 tests pass.
- Not changed: the gender error in `dolly-4116`.
- Files on `oren/b3-translation`: `data/processed/b3_translations.jsonl`, `data/samples/b3_review_check_1.csv`, `results/metrics/b3_translation_review.md`.
- Next: open the b3 pull request and mark b3 done on the board. b5 can use the translations.

## 2026-12-02 — Oren — Hand check of 30 b3 translations: 27 good, 3 with issues (task b3, in progress)
- Oren checked the 30 `check_1` translations from Ido's run: 27 good and 3 with issues, one per task type. None answered the prompt. Two issues are about names: one kept in English (Nationwide) and one transliterated (East County), which the instruction allows. The third is a word choice.
- Outside the 30: one prompt has an English note before the translation (`dolly-4926`), and one has a gender error (`dolly-4116`). Neither was fixed.
- Sheet and summary on `oren/b3-translation`: `data/samples/b3_review_check_1.csv` and `results/metrics/b3_translation_review.md`. Oren wrote the verdicts in chat, and Claude copied them into the sheet.
- Open (Oren): accept the translations as they are, or change the name rule and translate all 200 again (then check the 30 `check_2` prompts). Also decide what to do with `dolly-4926`. Then open the b3 pull request and mark b3 done.

## 2026-12-02 — Ido — 200 b3 prompts translated with Claude Code; hand-check sheet ready (task b3, in progress)
- Ido's Claude ran `docs/B3_TRANSLATION_RUN.md` on Ido's Mac, with Claude Code signed in to Ido's Claude plan (`authMethod: claude.ai`). Branch `oren/b3-translation`, commit `14c07fa`. 24 of 24 tests passed before the run.
- 200 of 200 prompts translated, all `status: ok`, all on the first attempt. Every record reports `server_model: claude-opus-5-5` and Claude Code `2.1.316`. All 200 share one settings hash (`48e11770e2ce071c`), which matches `configs/translation.yaml` on the branch. Run time: about 12.5 minutes (9.4 minutes of model time).
- Automatic flags: `latin_text` 24, `question_mark_changed` 6, `missing_number` 5, `mostly_latin` 3, `too_long` 1, `added_line_breaks` 1, `wrapper_text` 0.
- The one prompt flagged `too_long` / `added_line_breaks` (`dolly-4926`, "What are some common types of snake plants?") is not an answer, but Claude added an English note before the translation ("Snake plant in Hebrew: סנסיווריה, also called ..."), then the translated question on a new line. Not fixed, per the guide.
- Hand-check sheet: `data/samples/b3_review_check_1.csv` (30 prompts, 10 per task type), empty.
- Next: Oren fills in the sheet and closes b3.

## 2026-12-02 — Oren — Claude trial approved; Ido will run the full translation (task b3, in progress)
- Oren read the 10 Claude translations from trial 3 and approved them. The instruction and model stay as they are for the full run.
- Agreed by Ido and Oren: Ido runs the translation of all 200 prompts on his Claude plan, because he has more Claude usage left. b3 stays Oren's task: Oren hand-checks the 30 check_1 prompts and closes it.
- Step-by-step guide for Ido's Claude: `docs/B3_TRANSLATION_RUN.md`.
- Next: Ido runs the guide and pushes `data/processed/b3_translations.jsonl` and the empty `data/samples/b3_review_check_1.csv` to `oren/b3-translation`; then Oren does the hand check.

## 2026-12-02 — Oren — Claude translation trial on the 10 trial prompts (task b3, in progress)
- Oren signed in to Claude Code with the Claude plan (no API key) and approved the instruction. Claude ran the 10 trial prompts with `claude-opus-5-5`. All 10 were translated on the first attempt, in about 51 seconds.
- By Claude's reading, none of the 10 has a serious problem. Smaller issues: a word left out (row 4), "כאילו אתה אמא" (row 8), and a translated product name with an added word (row 10). Oren has not reviewed them yet. The only automatic flags were 2 `latin_text` flags, for names kept in English.
- Files and notes: `results/experiment_logs/b3_trial_3_claude/` on branch `oren/b3-translation`. These outputs are not used as translations.
- Next: Oren reviews the 10. If they are good, translate all 200, then Oren hand-checks the 30 check_1 prompts.

## 2026-12-02 — Oren — Claude Code translation ready, not run yet (task b3, in progress)
- Following D-026, `src/data/translate_prompts.py --model claude` translates through Claude Code (`claude -p`) on Oren's plan, using `claude-opus-5-5` at medium effort. Branch `oren/b3-translation`.
- Each call runs in an empty folder, with no tools, personal settings, CLAUDE.md, plugins, hooks, MCP servers or saved session. Any ANTHROPIC_* variable is removed first, so an API key is never used. Each record saves the full system prompt and message, the model name and Claude Code version reported back, and the session id. The run stops with an error if Claude Code reports a different model. Claude Code does not expose temperature or seed, so repeated runs can give different translations.
- The instruction is the same as version 2 (DictaLM trial 2). Claude Code takes one message, so the three example translations are in the system prompt.
- Checked: 24 of 24 tests pass (with a fake Claude Code; no real call). The settings of the DictaLM trials still match their saved records. A test call reached Claude Code, but the sign-in had expired, so no prompt was translated.
- Next: Oren signs in to Claude Code (`claude auth login`) and approves the prompt; then run the 10 trial prompts, Oren reviews them, and only then translate all 200.

## 2026-12-02 — Oren — No Kaggle GPU for the 24B trial (task b3, in progress)
- Oren asked to run the trial again with a GPU, so both DictaLM models could translate the same 10 prompts. When the GPU T4 x2 accelerator was selected in Chrome, Kaggle asked for identity verification through Persona (smartphone or webcam). Oren chose not to verify.
- Nothing ran. Checked afterwards: the notebook accelerator is still None, and there is no active session.
- So 24B cannot run on Oren's Kaggle account. The translator is decided in the joint talk (`docs/MODEL_ROLES_MEETING.md`).

## 2026-12-02 — Ido — b7 smoke tests; pilot runs on gpt-5-mini only (D-030)
- Smoke test on Ido's Mac, 10 b2 prompts x 2 conditions (`data/raw/generations/b7_smoke/`, branch `ido/b7-smoke-generators`): Mistral returned 402 (the free plan has no API access; we do not pay). Qwen 3.8 27B on Groq: 20 of 20 calls ok, but the Hebrew is weak (made-up words and facts, one answer fully in English, one refusal). Gemma 4 31B on AI Studio: good, correct Hebrew in 2 answers; it writes English reasoning in `<thought>` tags (the script now removes them); every other call got 503.
- Code on the branch: the script stops a generator at once on 401/402/403 errors; it removes `<think>`/`<thought>` blocks. 31 of 31 tests pass.
- Decided (D-030): pilot with `gpt-5-mini` only; Gemini is the only LLM judge. Board updated: b5 (one generator), b7 (now "choose generators 2 and 3"), f3 (Gemini judge), f4 (one joint judge, D-028).
- Next: b3 translations, then b5; retry Gemma for b7 later.

## 2026-12-02 — Ido — b4 marked done; Gemini disabled as a generator
- b4 marked done on the board: the generation script was merged in pull request 4. Running it on real data is b5; choosing generators 2 and 3 is b7.
- On branch `ido/b7-smoke-generators`: `gemini` set to `enabled: false` in `configs/generation.yaml` (Gemini is the LLM judge only, and its free tier allows 20 requests per day); fixed the outdated D-024 comment in `configs/prompt_template.yaml` (confirmed by Oren on 2026-12-01); `test_real_config_loads` now expects only `gpt-5-mini`. 29 of 29 tests pass.

## 2026-12-02 — Ido — b7 smoke-test code ready; LLM judge is Gemini only
- Ido decided (for both): the zero/few-shot LLM judge is Gemini only. Generators 2 and 3 wait for the b7 smoke test of Mistral Medium and Qwen (Groq).
- Branch `ido/b7-smoke-generators`: new `openai_compatible` provider in `src/data/generate.py` (base URL and key variable from the config; removes inline `<think>` blocks and logs that it did), disabled `mistral` and `qwen` entries in `configs/generation.yaml`, `MISTRAL_API_KEY` and `GROQ_API_KEY` in `.env.example`, and `src/utils/list_models.py` to list model ids. 29 of 29 tests pass; a dry run builds the 20 prompts (10 b2 prompts x 2 conditions, D-024 wording).
- Not run: the cloud session cannot reach the Mistral or Groq APIs and has no keys. Ido runs the smoke test on his Mac.
- Next: run b7, read the 40 answers, decide generators 2 and 3 (DECISIONS.md).

## 2026-12-01 — Ido — Model roles partly decided (D-026 to D-029)
- Ido (for both): one model per role (D-026); Claude translates through Claude Code and is not a generator; open generators allowed if their Hebrew is good (D-027, updates D-017); one joint BERT judge (D-028); pilot balance 67/67/66 confirmed (D-029). Dates on the board do not change.
- Still open: the generators besides `gpt-5-mini`, and the LLM judges. Gemini can be used where no API is needed (Oren has Google AI Pro); its free API tier is too small for generation.
- Board: task f4 ("compare one joint classifier vs one per model") needs to change after D-028; not changed here.

## 2026-12-01 — Oren — b1, b2 and b4 merged into main; D-024 confirmed
- Ido approved the merges (confirmed by Oren). Merged b1 (pull request 2), b2 (3) and b4 (4), in this order. Claude opened pull requests 3 and 4 and merged all three from Oren's GitHub account, at Oren's request.
- b4 had a new commit with the D-024 wording, so Claude asked Oren before merging it. Oren confirmed D-024, and it is now active. D-025 (classification) is still open.
- Checked: `main` has exactly the same files as the version tested before the merge, and 28 of 28 tests pass on it (no API calls). A temporary copy of `main` with `oren/b3-translation` had no conflicts, and 43 of 43 tests passed.
- The b4 smoke run used the D-022 wording, so the D-024 wording has not been run on real models yet.
- A comment in `configs/prompt_template.yaml` still says that D-024 is waiting for Oren. It is out of date and should be fixed in the next code change.
- No branches were deleted. b3 was not merged, and the board was not changed. Ido decides whether b4 is done on the board.
- Next: the joint decision on model roles (`docs/MODEL_ROLES_MEETING.md`), D-025, and whether to ask the lecturer about D-024.

## 2026-12-01 — Ido — Proposal deck updated after five review rounds; D-024 and D-025 proposed
- Replaced `slides/proposal.pptx` and `slides/proposal.pdf` with the revised deck (5 content slides, a summary slide, appendices A–E; 19 slides). The PPTX is image-based (one picture per slide, speaker notes kept); an editable version can be exported from the deck's source in Claude.
- Main changes in the deck: symmetric prompt templates (E, H, ablation H⁻), four task types, an artifacts-only baseline, a success rule (AUC at least 0.60 with the CI lower bound above 0.5, and a gain over the artifacts baseline of at least 0.05 with Holm correction across generators), a paired simulation of CI width and power for 225 prompts, a DictaBERT training recipe, a rights matrix for the sources, related work, risks and a budget slide.
- Proposed D-024 (Hebrew condition also says "ענה בעברית") and D-025 (classification as a fourth task type); both wait for Oren. D-024 is implemented on `ido/b4-generation`.
- Not changed: the choice of generators is still open (the deck says the other two generators are still being chosen).
- Next: Oren confirms D-024 and D-025; re-run b1 if D-025 is confirmed.

## 2026-12-01 — Oren — Both model summaries connected for the joint decision (nothing decided)
- `docs/MODEL_ROLES_MEETING.md` is now the starting point for the talk. It includes the proposal from `docs/MODEL_OPTIONS.md` and shows where the two documents agree and differ. Ido's file was not changed.
- Corrected the summary to match `docs/LECTURER_SPEC.md`: the lecturer does not say "commercial" (D-017 does) or ask for three generators, and leaves open whether to train one judge on all generators or one per generator.
- Branches: `ido/prompt-sources` (b1, open pull request), `ido/b2-wording`, `ido/b4-generation` and `oren/b3-translation` are not in `main`. Trial merges of the b3 and b4 branches with `main`, and with each other, had no conflicts. The combined code was not tested. No branch was merged or deleted.
- Next: Ido and Oren decide the model roles and the merge order. b3 is still in progress.

## 2026-12-01 — Oren — Summary ready for the joint decision on model roles
- Oren reports that Ido and Oren worked in parallel, each with their own Claude, and reached similar conclusions. They will make the final choice together, with one Claude. Ido's latest conclusions are not in the repo yet.
- Added `docs/MODEL_ROLES_MEETING.md`: the requirements, findings, options, decisions to make and where the work is. Nothing in it is decided.
- All of Oren's b3 work so far is pushed: the code, the 200 English prompts and both 12B trials are on `oren/b3-translation`. The 200 translations and the 30-prompt hand check are not done.
- Next: Ido adds conclusions to the summary; then Ido and Oren decide and record the decisions. b3 continues after that.

## 2026-12-01 — Ido — Generator options compared for the joint decision (nothing decided)
- Wrote `docs/MODEL_OPTIONS.md`: what the lecturer asks for generators, the smoke-run findings, and the candidates for the second and third generator (Claude, Gemini Flash / Flash-Lite, Gemma 3 27B on AI Studio, Qwen3 8B on Ollama, non-OpenAI models sold by Azure), with cost and limits.
- Ido's proposal for the session: pilot (b5) on `gpt-5-mini` only; check Azure quota for non-OpenAI models; otherwise Gemma 3 27B as the second generator; Qwen3 8B via Ollama as an optional third.
- Next: Ido and Oren decide the generators, the judge setup (f4) and what to pay for, in one session, and log the decisions.

## 2026-12-01 — Ido — Lecturer's specification saved verbatim; summary corrected
- Found the lecturer's specification in Ido's mail: an email of 2026-11-12 (the repo had dated it 2026-11-27, the day we adopted it as D-017). Saved its full text in `docs/LECTURER_SPEC.md` and linked it from `README.md` and `docs/PROJECT.md`; that file wins where the summary differs.
- Corrected `docs/PROJECT.md` to match it: the lecturer names "ChatGPT, Anthropic, etc." (not Google), asks for a detectability number per model, and leaves joint vs per-generator training as a question ("join ... or per generated model?") rather than asking to compare both. Our plan to compare both is now an open question (`docs/OPEN_QUESTIONS.md`).
- Not changed: D-017 (decisions are append-only; its date refers to when we adopted the spec), and the "What the lecturer checks" table in `docs/ROADMAP.md`, which still lists the joint vs per-model check (f4) until we decide.

## 2026-12-01 — Oren — Model roles and script access checked (nothing decided)
- Oren asked about using GPT as the generator, Claude as the translator and Gemini as the judge. GPT alone does not meet the requirement for several generators (D-017, D-006). Logged in `docs/OPEN_QUESTIONS.md`.
- Checked the official Anthropic and Google pages on using their plans from scripts. Google AI Pro and Ultra plans may include monthly credits for the Gemini API, which may help with the Gemini quota problem. Details, sources and what was not checked are in `docs/OPEN_QUESTIONS.md`.
- No billing was set up, no model was called, and no code or data changed.
- Next: Oren and Ido decide the roles and the Gemini route.

## 2026-12-01 — Oren — Claude's role and LLM judges discussed (tasks b3 and f3, nothing decided)
- Oren's position: if using Claude as a generator needs the paid API, leave it out as a generator. Oren also asked about an advanced Gemini model as a judge. Both are logged in `docs/OPEN_QUESTIONS.md` and wait for Ido.
- No code or data changed.

## 2026-12-01 — Oren — Trial 2 notes agreed, Claude considered as translator (task b3, in progress)
- Oren agreed with Claude's notes on the second 12B trial (3 of 10 translations have serious problems). Oren saw the notes before answering, so this is not an independent review.
- Oren asked whether Claude can translate the prompts. This is technically possible, but it depends on Claude's role in the project, so it is logged as an open question. Nothing was translated with Claude.
- Checked: Claude Code 2.1.322 is installed on Oren's computer and has a non-interactive mode with a model option. Not checked: a real call, usage limits, or whether the model version can be fixed.
- Next: Oren and Ido decide Claude's role and the translation model.

## 2026-12-01 — Oren — Second 12B translation trial (task b3, in progress)
- The same 10 prompts ran again on a Kaggle CPU session with instruction version 2. Claude downloaded the output from Kaggle at Oren's request. Files and notes: `results/experiment_logs/b3_trial_2_12b/` on branch `oren/b3-translation`. These outputs are not used as translations.
- Better than trial 1: the problems in rows 1-3 are fixed, and rows 5 and 8 are no longer answered. By Claude's reading, serious problems remain in 3 of 10: a technical term translated word for word (row 6), a wrong instruction form and meaning (row 8), and an instruction that was replaced by the start of a review (row 10). Oren has not reviewed trial 2 yet.
- The automatic flags did not identify these problems, so they cannot replace reading the translations.
- Claude's recommendation: do not translate all 200 with 12B and this setup. The next model is an open question (see `docs/OPEN_QUESTIONS.md`).
- Next: Oren reviews trial 2; Oren and Ido choose how to continue. b5 is still waiting for b3.

## 2026-12-01 — Ido — Generation script and smoke run (task b4); Gemini free tier too small
- Branch `ido/b4-generation` (based on `ido/b2-wording`, which holds `configs/prompt_template.yaml`); PR to `main` still to open.
- `src/data/generate.py` (`python -m src.data.generate`): builds both conditions from the D-022 wording (adds "." to prompts without final punctuation), sends one fresh single-message chat per sample, and appends one JSONL record per answer to `data/raw/generations/<run-name>/<generator>.jsonl`. Each record holds the prompt id, task type, condition (= label), exact prompt text and messages, generator, requested model (Azure: the deployment name) and the version the API served, sampling settings, answer, finish reason, token usage (incl. reasoning tokens), every attempt with its error and latency, simple text checks (length, Hebrew and Latin letters, over 280, emoji), a settings hash, SDK version and the code commit.
- Robustness (b2 notes): empty answers, token-limit or safety stops and API errors are retried (3 attempts, waits of 10/30/90 s) and every failed attempt is kept. Re-running the same command resumes and retries only failed or missing samples. Files made with other settings (model, sampling or wording) are never mixed. A generator stops at once if the API serves a model version other than the pinned one, or on a daily-quota error. Per-generator rate limits; `--dry-run` builds the prompts without calling anything; `--limit N` uses the first N prompts.
- `build-inputs` joins the b3 English sample with the b3 translations (only `status: ok`). Until b3 is done, `data/samples/b4_smoke_inputs.jsonl` holds the 10 b2 prompts (Hebrew translated by Claude in b2).
- `configs/generation.yaml`, pilot settings (Ido; Oren to confirm, see `docs/OPEN_QUESTIONS.md`): `gpt-5-mini` (Azure, pinned to `gpt-5-mini-2025-08-07`) and `gemini-4-hydrogen` (AI Studio, the b2 model); one answer per prompt, condition and generator; synchronous calls (batch APIs left for c2). Each model keeps its default sampling, pinned explicitly: `gpt-5-mini` rejects temperature and top_p, so only `reasoning_effort: medium` is set; Gemini uses temperature 1.0 (Google's recommendation for Gemini 3 models), thinking level high and a fixed seed. A disabled Claude entry is ready.
- Smoke run on Ido's Mac (10 b2 prompts x 2 conditions x 2 models; output committed in `data/raw/generations/smoke/`):
  - `gpt-5-mini`: 20 of 20 ok on the first attempt, served `gpt-5-mini-2025-08-07`, all in Hebrew, 60 to 243 characters, 4 to 14 s per call, about 400 reasoning tokens per short answer.
  - Gemini: 1 of 20 ok (157 s). The others failed with `503 UNAVAILABLE` (high demand), one read timeout, and then `429 RESOURCE_EXHAUSTED`: the free tier allows only **20 requests per day** for `gemini-4-hydrogen`. The pilot needs 400 Gemini requests (200 prompts x 2), so the free tier cannot run it. The first version spent all 3 attempts per sample after the quota was used up; the script now stops the generator instead, and the timeout is 300 s.
- Checked: 23 of 23 tests pass in `tests/test_generate.py` and `tests/test_secrets.py` (fake models, no API calls).
- Next: decide the Gemini route (open question); then b5 runs the pilot on the b3 translations.

## 2026-12-01 — Oren — Own API access and environment (task a5, key check passed)
- Local environment: Python 3.13.2 in `.venv` (`environment.yml` says 3.11, which is not installed on Oren's computer). Installed `requirements.txt` from `oren/b3-translation`; 21 of 21 tests pass with pytest on that branch.
- Azure for Students: Italy North is not allowed on Oren's subscription, so the Foundry project is in Poland Central (App Insights off in the creation form). Two university tag policies are set to `DoNotEnforce`; the project was created without adding tags.
- Deployed `gpt-5-mini` version `2025-08-07` (Global Standard, 100K of 500K TPM, default guardrails). Turned off automatic version upgrades and confirmed the saved setting.
- Budget on the subscription: USD 50 with an annual reset, and email alerts on actual cost at USD 25 and USD 50. No automatic actions.
- Confirmed that each of us creates and pays for our own keys (D-023). Added a question for Ido about automatic upgrades on his deployment. Updated `docs/SETUP.md`.
- Key check on Oren's computer (`python -m src.utils.check_api_keys`): Azure OpenAI OK (`gpt-5-mini-2025-08-07` answered), Google Gemini OK (28 models visible; this lists models and does not generate text), Anthropic SKIPPED (no key).
- An earlier run failed: the Azure and Gemini keys were missing, and a link had been pasted as the Anthropic key, so the check sent the link to Anthropic. No API key was sent to the wrong provider. Before running the check, make sure each value is in the right field and unused fields are empty.
- Next: Ido checks the upgrade policy on his deployment (see `docs/OPEN_QUESTIONS.md`); Oren marks a5 done on the board.

## 2026-12-01 — Oren — First 12B translation trial, instruction changed (task b3, in progress)
- Oren ran the 10-prompt trial with the 12B model on a Kaggle CPU session. The build, the download, the model server and the pipeline all worked. Speed: about 1.6 output tokens per second.
- The model answered 3 of the 10 prompts instead of translating them. All 3 were instructions, and the `too_long` flag marked all 3. Oren also marked unnatural word order, a wrong tense, a space after a prefix, and added meaning. Oren has not commented on one prompt (row 4).
- Likely cause: the request to translate was only in the system prompt. Instruction version 2 repeats it next to every prompt, adds three example translations (written by Claude, not from the prompt pool, Oren still has to check them) and makes the rules more specific. Temperature changed from 0.6 to 0.2. The changes were made together, so we cannot tell how much each one helps.
- Trial output, Oren's comments and the findings: `results/experiment_logs/b3_trial_1_12b/` on branch `oren/b3-translation`. These outputs are not used as translations.
- Checked: 22 of 22 tests pass, including a new test that the examples are not in the prompt pool. Not checked yet: whether version 2 fixes the problem. Trial 2 uses the same 10 prompts, so it can look better than the full run.
- Next: Oren checks the three examples and runs trial 2 (12B, CPU). 24B has not run yet, so the model is still not chosen.

## 2026-12-01 — Oren — CPU option for the translation trial (task b3, in progress)
- Oren waited almost 4 hours for Kaggle and no cell ran. Other users report the same on Kaggle's forum (e.g. product-feedback/760923, with reports up to 30 November): T4 x2 sessions stay queued for hours, while two users report that CPU notebooks run right away. We found no official explanation or expected fix time.
- The notebook now has a `DEVICE` setting. `"cpu"` (the default) needs no GPU and runs only the 12B model; `"gpu"` works as before, with both models. 24B is blocked on the CPU because its long reasoning could pass the 15-minute limit per request. The run log now also records the device and the number of CPU cores. The sample, models, instruction and sampling settings did not change. Branch `oren/b3-translation`.
- A CPU trial tests the pipeline, the instruction and the 12B translations. It does not compare the two candidates, so the model question stays open.
- Checked: the settings and machine checks with fake hardware, a dry run of the display and save cells, no undefined names, and 21 of 21 tests pass. Not checked yet: the real CPU build, memory, speed and the translations.
- Next: Oren runs the 12B trial on a Kaggle CPU session. 24B still needs a GPU.

## 2026-12-01 — Oren — Translation notebook also runs on Kaggle (task b3, in progress)
- When Oren tried to select a T4, Colab answered "No backend with GPU available", so the notebook was never run there. Moving the trial to Kaggle.
- Renamed the notebook to `notebooks/02_translate_prompts_gpu.ipynb` (was `02_translate_prompts_colab.ipynb`). It detects Kaggle or Colab. On Kaggle it needs the GPU T4 x2 accelerator with Internet on, and keeps only the results in `/kaggle/working`; the models and the build stay outside it. The run log now also records the platform. The sample, models, instruction and sampling settings did not change. Branch `oren/b3-translation`.
- Kaggle's docs (read on 2026-12-01): T4 x2 is offered, sessions last up to 12 hours, the GPU quota is 30 hours per week or sometimes more, and up to 20 GB is saved from `/kaggle/working`. Third-party sources say GPU use needs phone verification; not confirmed in the official docs we read.
- Checked: notebook structure and syntax, no undefined names, a dry run of the display and save cells with fake results (Kaggle and Colab, trial and full), and 21 of 21 tests pass. Not checked yet: the build, the model servers and the translations on a real GPU.
- Next: Oren runs the trial on Kaggle.

## 2026-12-01 — Oren — Translation pipeline ready, nothing translated yet (task b3, in progress)
- Branch `oren/b3-translation`, based on `ido/b2-wording`, so its PR depends on the b1 and b2 work reaching `main`.
- Sampled 200 prompts with a fixed seed (`src/data/translation_sample.py`): 67 open QA, 67 brainstorm, 66 short writing. Pool: 7,509 prompts (7,615 unflagged minus 106 that match a simple time-word filter). By source: Dolly 134, no_robots 66; 60 of the 67 brainstorm prompts are from Dolly. Output: `data/processed/b3_prompts_en.jsonl`; counts: `results/metrics/b3_sample_counts.json`.
- Review groups were drawn at random before any translation, with no overlap: 10 trial prompts, 30 for the hand check (10 per task type), and 30 more for a new check if the instruction changes and all 200 are translated again.
- `configs/translation.yaml` pins two DictaLM 3.0 candidates (24B Thinking Q4_K_M, Nemotron 12B Instruct Q6_K), the llama.cpp commit, the sampling settings and the instruction. The model is not chosen yet (see `docs/OPEN_QUESTIONS.md`). Temperature, top_p and top_k follow the 24B generation config; its frequency penalty is not used.
- `src/data/translate_prompts.py` saves the source, translation, full messages, model and settings, raw response and every attempt. It can resume, and it refuses to mix settings in one file. Automatic checks (e.g. leftover Latin text, missing numbers, unusual length) only flag a translation. The hand-check sheet leaves these flags out and is filled in by Oren. The length and language instructions are not translated here; b4 adds them.
- `notebooks/02_translate_prompts_colab.ipynb` builds llama.cpp from the official source and runs the models on a Colab GPU, without API keys.
- Checked: the sample is identical when drawn again; 21 of 21 tests pass (called directly, because pytest is not installed on Oren's computer); the notebook's structure and code syntax are valid; both pinned model links respond. Not checked yet: the Colab run itself (build, GPU memory, speed), the real server call, and translation quality.
- Confirmed the b1 sources and filters (D-021) and the b2 wording (D-022).
- Next: Oren runs the trial; we choose the model and fix the instruction; translate all 200; Oren hand-checks 30; summarize the issues. b5 needs these translations, so it is waiting for b3.

## 2026-11-30 — Ido — "Answer in Hebrew" wording hand-tested (task b2)
- Ran prompts by hand (Claude driving Ido's browser) in the Azure AI Foundry playground (`gpt-5-mini`, no system prompt, tools off) and Google AI Studio (`gemini-4-hydrogen`, grounding off), one fresh chat per prompt. Branch `ido/b2-wording` (based on `ido/prompt-sources`).
- 10 unflagged prompts from the b1 pool (4 open QA, 3 brainstorm, 3 short writing, fixed seed); Hebrew versions translated by Claude for this pilot only (not the b3 translation).
- Round A (3 prompts, both models): `Answer in Hebrew.`, `Respond in Hebrew.` and `Write your answer in Hebrew.` behaved the same. Length: "under 280 characters" kept the task form; "tweet" made Gemini add emojis; "1-2 sentences" turned lists and poems into prose.
- Proposed fixed wording (`configs/prompt_template.yaml`): `Answer in Hebrew.` at the end of the English prompt only; `Keep the answer under 280 characters.` (Hebrew: `שמור על התשובה מתחת ל-280 תווים.`) in both conditions, so length is not a label cue. Pending Oren (see `docs/OPEN_QUESTIONS.md`).
- Round B: 40 samples (10 prompts x 2 conditions x 2 models) in `data/samples/b2_manual_runs.jsonl`. All in Hebrew, all under 280 characters, no preambles. Latin script appears in both conditions (named entities); GPT adds English or scientific names in parentheses slightly more often with the English prompt (5 vs 3 of 10). Summary: `results/metrics/b2_wording.md`.
- Notes for b4: retry and log empty or error responses (Gemini returned 2 empty answers and 1 internal error); add "." to source prompts without final punctuation before appending instructions; one run was discarded because the input still held the previous prompt.
- Not pushed from this session (push is blocked here): Ido pushes `main` and `ido/b2-wording` from his Mac.
- Next: Oren confirms the wording; b4 uses `configs/prompt_template.yaml`.

## 2026-11-30 — Ido — Prompt sources chosen (task b1)
- Added `src/data/prompt_sources.py` (`python -m src.data.prompt_sources`): downloads `HuggingFaceH4/no_robots` (10,000 rows, revision `e6f9a4ac`) and `databricks/databricks-dolly-15k` (15,011 rows, revision `bdd27f4d`), keeps short-answer task types without reasoning, and writes the candidate pool and counts. Tests in `tests/test_prompt_sources.py`. Branch `ido/prompt-sources`.
- Kept categories: no_robots Generation, Open QA, Brainstorm; Dolly open_qa, general_qa, brainstorming, creative_writing. Dropped: tasks with an attached passage (closed QA, summarization, extraction, rewrite), chat (multi-turn), classification (near one-word answers), coding. Also dropped: system messages, rows with Dolly context, prompts over 300 characters, and prompts whose human reference answer is over 500 characters (proxy for "leads to a short answer"); exact duplicates removed.
- Result: 8,130 candidate prompts in `data/processed/prompt_candidates.jsonl`: open QA 5,091 (no_robots 857, Dolly 4,234), brainstorm 1,539 (125, 1,414), short writing 1,500 (1,266, 234). Full table: `results/metrics/prompt_sources_counts.md`; revisions and settings: `results/metrics/prompt_sources_meta.json`.
- Hand check of random samples per source and task type: answers are short and need no reasoning. Three problem groups are flagged (kept, not dropped) in the candidates file: English-only form constraints such as rhyme, haiku, acrostic (mostly short writing, 414 of 1,500), embedded text to translate (66), reasoning or calculation (31). 7,615 prompts have no flag. Also seen: some time-sensitive prompts ("current prime minister", "right now") and occasional Dolly mislabels (classification items under open_qa).
- The categories and thresholds are Ido's choice, not yet agreed with Oren (see `docs/OPEN_QUESTIONS.md`). Licenses to cite: no_robots CC BY-NC 4.0, Dolly CC BY-SA 3.0.
- Next: b3 (Oren) samples 200 prompts from the unflagged pool for the pilot translation; c1 builds the final list.

## 2026-11-30 — Ido — Azure for Students set up
- Created Foundry project `hebrew-prompt-detection` (subscription Azure for Students, region Italy North; App Insights off). North Central US and Sweden Central were blocked by the student region policy.
- Deployed `gpt-5-mini` (Global Standard, 100K TPM) as a test deployment. Most models have zero quota on the student subscription; `gpt-5-mini` had 500K TPM. This limits which GPT models can be generators (see the generator open question).
- `docs/SETUP.md` updated with these steps.
- Key check on Ido's Mac (branch `ido/repo-setup`): Azure OpenAI OK (`gpt-5-mini-2025-08-07` answered), Google Gemini OK (AI Studio free-tier key), Anthropic skipped (no key; pending the Claude open question).
- PR #1 merged into `main` (tests pass on main). Next: b4 (generation script).
- Board: a4 marked done; added a5 for Oren (own API keys and environment via `docs/SETUP.md`, due 2026-12-02).

## 2026-11-30 — Ido — Repo prepared for code (task a4)
- Added the full folder layout from the lecturer's GitHub submission guide (D-020), `.env.example`, `requirements.txt`, `environment.yml`, and stricter `.gitignore` rules for `.env` files. Branch `ido/repo-setup`, PR to `main`.
- Added `src/utils/check_api_keys.py` (checks Azure OpenAI, Gemini and Anthropic keys without printing them) and `tests/test_secrets.py` (guards: `.env.example` has no values; `.env` ignored and untracked). Tests pass; the check script was run with empty and fake keys.
- Added `docs/SETUP.md`: environment setup and how each of us gets keys. The lecturer said there will be no course AI budget, so: GPT via Azure for Students (USD 100 credit), Gemini via the AI Studio free tier, Claude only with paid Anthropic credits (Claude in Microsoft Foundry is not available on student subscriptions).
- Not done yet: Ido still has to create his own keys and run the check locally.
- Next: merge the PR; Ido creates keys; Oren creates his own keys; then b4 (generation script).

## 2026-11-27 — Ido — Roadmap board restructured
- Ido found the first board hard to follow (internal codes, 64 tasks in one list). Rebuilt it: 8 phases with a one-line purpose each, 51 plain-language tasks (merged small ones), and a "what the lecturer checks" view grouped by slide for each milestone. No internal IDs shown on the board.
- Regenerated `docs/ROADMAP.md` from the same data (phases, checks, tasks).

## 2026-11-27 — Ido — Adopted the lecturer's spec; roadmap; proposal deck update
- The lecturer sent a detailed specification for the project (cross-lingual prompting detectability). Adopted it as binding (D-017); D-013 and D-014 superseded.
- Rewrote `docs/PROJECT.md` and `docs/OPEN_QUESTIONS.md` for the new spec; updated `README.md` and `CLAUDE.md`.
- Added `docs/ROADMAP.md` (D-018): milestones (interim 2026-12-09, final 2027-01-13, submission 2027-01-27), a 50-item requirement checklist built from the lecturer's guides, the course template and his spec, and 64 tasks split between Ido and Oren, each mapped to the requirements it covers. Shared Hebrew board for both of us; status sync and deadline emails by a scheduled task.
- Built the shared board: https://claude.ai/artifact/7SyTp7t47UyKH3HaHdjkUh (Oren needs an Editor invite to check off tasks).
- Updated the proposal deck to the new direction (D-019): https://claude.ai/artifact/SSH5fz5UPxVFSo4gLNzQ6X . PDF and PPTX exported to `slides/proposal.pdf` and `slides/proposal.pptx`.
- Set up the daily scheduled task (07:41 Israel time): mirrors board status into `docs/ROADMAP.md`, emails Ido and Oren 3 days and 1 day before each milestone and when a task is overdue.
- Next: Oren reviews the plan and split (T01); pilot run (T05 to T11).

## 2026-11-11 — Ido — Pivot to prompt-language detection
- Presented the v1 proposal (Hebrew impostor detection). Lecturer feedback: intent to impersonate cannot be inferred from text; suggested detecting whether Hebrew LLM output came from a Hebrew prompt or a prompt in another language.
- Agreed with Oren to pivot (D-012). Decided task structure, prompt languages and no human class (D-013 to D-015).
- Archived all v1 material in `archive/v1-impostor-detection/` (D-016). Rewrote `docs/PROJECT.md`, `docs/OPEN_QUESTIONS.md`, `README.md` and `CLAUDE.md` for the new direction. Renamed the repo to `hebrew-prompt-language-detection` (Ido, in GitHub settings).
- Next: resolve the open data-generation questions (prompt translation, content control, generators), consider a small pilot, then build the new proposal deck.

## 2026-11-06 — Ido — Proposal deck PPTX and PDF
- Added `slides/proposal.pptx` and `slides/proposal.pdf` (7 slides each), exported from the Claude Slides artifact, per the course repo requirement (slides in PPT and PDF format).

## 2026-11-06 — Ido — Proposal deck saved to repo
- Exported the final proposal deck (7 slides: title, 5 content slides, closing slide) to `slides/proposal.html` as a standalone HTML file. Speaker notes are kept in hidden `<aside>` elements.
- Fixed an unreadable "held out" row in the cross-generator matrix (slide 6) before export.
- Oren's full name (Oren Yehezkel) is now on the title and closing slides.

## 2026-11-06 — Ido — Proposal slides
- Built the proposal deck (title + 5 slides: Motivating Use Case, Task Description, Models & Methods, Data, Metrics & KPIs) as a Claude Slides artifact: https://claude.ai/artifact/SSH5fz5UPxVFSo4gLNzQ6X (private to Ido until shared).
- Content taken only from `docs/`; open questions marked TBD on the slides (D-011). Speaker notes include a suggested speaker split (not agreed).
- Slide 1 "how it's handled today" is general background, not yet backed by sources.
- Checked course material (`1023_ProjectRequirements`): proposal is due in week 5; interim (week 9) needs 3+ related papers, dataset EDA and a baseline.
- Next: Oren reviews the deck; agree on the speaker split; resolve open questions before the interim.

## 2026-11-06 — Ido — Documentation setup
- Set up the documentation structure: `CLAUDE.md`, `docs/PROJECT.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`, `docs/OPEN_QUESTIONS.md`.
- Recorded the project idea and the decisions made so far (D-001 to D-009).
- Next: proposal slides (5 slides).
