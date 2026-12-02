# c1 translation review (hand check of 30 prompts)

- Date: 2026-12-02
- Translations: `data/processed/c1_translations.jsonl`. Ido's Claude Code run translated all 1,500 c1 prompts (D-035) with `claude-opus-5-5`, using the b3 settings (`configs/translation.yaml`, settings hash `48e11770e2ce071c`, D-026). All 1,500 have `status: ok`. Two prompts outside this check were translated again with `--redo` (see `docs/PROGRESS.md`).
- Reviewer: Oren checked the 30 `check_1` prompts, 10 per task type. They were drawn before translation. Oren saw only the English and the Hebrew of each row, without the automatic flags or Claude's notes, in three groups of 10.
- Sheet: `data/samples/c1_review_check_1.csv`. Oren wrote "good" or a comment for each row in chat, and Claude copied the verdicts into the sheet. Process and format follow `results/metrics/b3_translation_review.md`.

## Result
| Task type | Good | With an issue |
|---|---|---|
| Open QA | 10 | 0 |
| Brainstorm | 10 | 0 |
| Short writing | 10 | 0 |
| **Total** | **30 of 30** | **0 of 30** |

No translation answered the prompt instead of translating it. All 30 were translated on the first attempt; none of them was redone.

| Row | Prompt id | Issue (Oren) |
|---|---|---|
| — | — | None |

## Pattern
- No issue repeats, so no prompt needs a new translation.
- Claude looked at the automatic flags only after Oren finished. Five of the 30 rows have a flag, and Oren marked all five good:
  - `latin_text`, 2 rows: a product name (row 2, `Delta Lake`) and a school name (row 27, `Thinkful`). The translation rules keep such names in English.
  - `missing_number`, 2 rows: row 23, where `Covid-19` became `קורונה`, and row 30, where `1870s` became `שנות ה־70 של המאה ה־19`.
  - `question_mark_changed`, 1 row: row 13. The English prompt ends with a period, and the translation ends with a question mark.
- In b3, 2 of 30 rows had an issue: one place name written in Hebrew letters instead of translated, and one word choice. Neither kind of issue showed up here.

## Limits
- 30 of 1,500 is a small sample. 0 of 30 does not show that the error rate is zero. With 0 of 30, the 95% upper bound on the error rate is about 10% (rule of three).
- One reviewer, with no second check.
- The 30 rows were drawn by task type, not by flag. Flagged prompts are a small part of the sample, so the check says little about them. Across all 1,500 prompts there are 172 `latin_text` and 14 `mostly_latin` flags.
- Claude Code does not expose temperature or seed, so a new run can give slightly different translations.
