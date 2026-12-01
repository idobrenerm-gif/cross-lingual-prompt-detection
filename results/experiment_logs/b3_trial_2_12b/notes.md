# Trial 2: DictaLM 3.0 Nemotron 12B (task b3)

- Date: 2026-12-01
- Run on Kaggle, CPU only (4 cores), instruction version 2, temperature 0.2, repo commit `756d936`.
- Same 10 prompts as trial 1, so this is not an independent test.
- Files: `b3_trial_12b.jsonl` and `b3_runs.jsonl`, unchanged copies of the run output.
- These outputs are not used as translations.
- Speed: about 1.5 output tokens per second. The translation step took about 10 minutes, including the model download.
- The notes below were written by Claude. Oren saw them next to the 10 translations and agreed with them on 2026-12-01, but did not write separate comments. Because Oren saw Claude's notes first, this is not an independent review. It is also not the 30-prompt hand check.

| Row | Prompt | Automatic flags | Claude's notes |
|---|---|---|---|
| 1 | Who conquered Constantinople | none | Natural question, better than trial 1 |
| 2 | Who founded Staples | none | Tense and name fixed |
| 3 | Price of Alaska | none | Spacing fixed |
| 4 | Glass for body piercings | none | Same as trial 1, no problem found |
| 5 | Birthday party ideas | none | Now translated. "הצג לי" is less natural than "תן לי" |
| 6 | Slides about delta in the lakehouse | none | "Lakehouse" became "אגם-הבית", a word-for-word translation that breaks the rule to keep such terms in English |
| 7 | Gifts for a teacher | none | No serious problem found |
| 8 | Facebook post for Maria | none | Not answered, but the translation is wrong: "כותבת" instead of the instruction "כתוב", and "last night" became "האחרון" attached to a wrong name for the prom |
| 9 | Emoji-only Twitter bio | none | Understandable; "באמצעות רק" is awkward |
| 10 | Review of swimming goggles | mostly_latin, latin_text | Still not translated as an instruction. The model changed "you" to "I", dropped "write", and started to present a review |

## Findings

- Better than trial 1: the problems in rows 1, 2 and 3 are fixed, and rows 5 and 8 are no longer answered.
- Serious problems remain in 3 of 10 prompts (rows 6, 8 and 10). In rows 8 and 10 the instruction itself is wrong or missing.
- No flag pointed to the problems in rows 6 and 8. In row 10, the flags came from the English product name and not from the missing instruction, and `too_long` was not raised. The flags cannot replace reading the translations.
- The example translations include a short-writing instruction, but both short-writing instructions (rows 8 and 10) are still wrong. 66 of the 200 prompts are short writing.
- Claude's recommendation: do not run all 200 prompts with this setup, and try a stronger model instead. More changes based on these 10 prompts could fit the instruction to them only.
