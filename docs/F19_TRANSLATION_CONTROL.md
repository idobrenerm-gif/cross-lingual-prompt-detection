# f19 - Translation control: does the signal survive another translator?

Status: **proposed**. Prepared by Ido (with Claude) on 2026-12-31, before any new translation or answer existed. Oren has not approved it yet. After approval, the rules below do not change once the first new answer is generated.

## Question

Every Hebrew prompt in the dataset was translated by Claude (D-026). Does `f12_all` (f16) detect the language of the prompt, or only the wording of Claude's translations?

## Data

- 200 prompts from the c3 **train** part (67 open QA, 67 brainstorm, 66 short writing), seed 20261231: `data/processed/f19_prompts_en.jsonl`. The c3 test part and f14 are not used.
- **H'**: a second Hebrew translation by `gemini-4-neon-medium` (chosen by Ido on 2026-12-31, before any translation), through the Antigravity CLI on Oren's plan, with the instruction and examples of c1. It is not a generator, not part of the detector and not from the Claude family. It is also the planned extra judge of f3, which does not judge the f19 answers.
- New answers: condition `he_prompt` only, one per prompt and generator (400 in total), with the c2 settings. The settings hashes and served models must equal those of c2. The E answers and the original H answers are reused.

## Gates before generation

1. Trial: 9 prompts. They only show that the setup works. A change to the instruction needs a new settings hash and a note here.
2. Oren checks the 30 translations of `check_1` by hand. With 3 or more serious errors (changed meaning, or the prompt answered instead of translated), nothing is generated until both decide what to do.

## Scoring

The detector is `f12_all`, unchanged: one logistic regression per generator. Each prompt is scored by the model trained on the four c3 folds that do not contain it. Nothing is trained or tuned on the new answers.

| arm | answers compared | Hebrew prompt given to the detector |
|---|---|---|
| A, reference | E vs H | original |
| B | E vs H' | original |
| C | E vs H' | new |

The `echo` and likelihood-ratio features depend on the Hebrew prompt. The E answers are therefore scored again for arm C, so that both answers of a pair always get the same two prompts. GPU work per language model: 200 x 2 answers under the new Hebrew prompt for E, and the H' answers under three prompts (English, original Hebrew, new Hebrew), 1,600 answer scores in total.

## Analysis

- Main numbers: AUC of B and of C per generator, with a 95% bootstrap interval over prompts, and the paired differences B - A and C - A. Holm correction over these four differences.
- An arm **holds** if its interval is above 0.5 and its difference from A is not significant after Holm. It **weakens** if its interval is above 0.5 and the drop is significant. It **collapses** if its interval includes 0.5.

| B | C | reading |
|---|---|---|
| holds | holds | no sign that the signal depends on Claude's wording |
| weakens or collapses | holds | there is a signal, but the detector needs the exact wording that was sent |
| weakens or collapses | weakens or collapses | the f16 result depends at least partly on Claude's translations |
| holds | weakens or collapses | unexpected; reported as inconclusive |

- The generators are read separately. If they disagree, both readings are reported.
- Secondary, descriptive only: length-matched AUC (within 10 characters); AUC by task type; AUC of H against H' under the original prompt, which measures dependence on the wording directly; the result without prompts whose two translations are identical.
- A prompt without a usable translation or answer is left out of all three arms for that generator. The number is reported.
- The result is reported whatever it is. It is not used to choose or tune a detector.

## What it cannot show

- H' is also a translation. If the signal holds, dependence on one translator becomes unlikely, but an effect of translated text in general is not ruled out. That needs prompts written in Hebrew.
- Precision is limited. On these 200 prompts, arm A gives 0.643 [0.602, 0.683] for gpt-5-mini and 0.661 [0.623, 0.699] for Nemotron (one-off run on the existing scores, 2026-12-31). A collapse would be visible, a small drop would not. "Holds" does not mean "no change".

## Commands

Translation runs on Oren's computer (Antigravity CLI, `docs/SETUP.md` 2.2.1):

```bash
python -m src.data.translate_prompts translate --model gemini --group trial --sample data/processed/f19_prompts_en.jsonl --output results/experiment_logs/f19_trial/gemini.jsonl
python -m src.data.translate_prompts translate --model gemini --sample data/processed/f19_prompts_en.jsonl --output data/processed/f19_translations.jsonl
python -m src.data.translate_prompts review-sheet --group check_1 --translations data/processed/f19_translations.jsonl --output data/samples/f19_review_check_1.csv
```

After gate 2:

```bash
python -m src.data.generate build-inputs --sample data/processed/f19_prompts_en.jsonl --translations data/processed/f19_translations.jsonl --output data/processed/f19_inputs.jsonl
python -m src.data.generate run --inputs data/processed/f19_inputs.jsonl --run-name f19_retranslation --conditions he_prompt
```

The scoring and analysis code is not written yet.
