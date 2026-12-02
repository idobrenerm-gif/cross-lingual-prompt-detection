# b3 translation review (hand check of 30 prompts)

- Date: 2026-12-02
- Translations: `data/processed/b3_translations.jsonl`, 200 prompts translated by Claude (`claude-opus-5-5`) through Claude Code on Ido's plan (D-026). All 200 have `status: ok`, the same settings hash (`48e11770e2ce071c`), and were translated on the first attempt.
- Reviewer: Oren, on the 30 `check_1` prompts (10 per task type). These prompts were drawn before any translation and were not used to write the instruction. Oren saw only the English and the Hebrew, without the automatic flags or Claude's notes.
- Sheet: `data/samples/b3_review_check_1.csv`. Oren wrote "good" or a comment for each row in chat, and Claude copied the comments into the sheet. Oren did not rate how serious each issue is, so the issue rows are marked `issue`. Claude chose `issue_type` from Oren's words.

## Result
| Task type | Good | With an issue |
|---|---|---|
| Open QA | 9 | 1 |
| Brainstorm | 9 | 1 |
| Short writing | 9 | 1 |
| **Total** | **27 of 30** | **3 of 30** |

No translation answered the prompt instead of translating it.

| Row | Prompt id | Issue (Oren) |
|---|---|---|
| 3 | `dolly-10412` | "Nationwide" was not translated at all (`מה Nationwide עושה?`) |
| 13 | `dolly-12407` | "East County" was written as `איסט קאונטי`; it should be `המחוז המזרחי` |
| 29 | `no_robots-096916c7…` | "Mention" should be `תציין`, not `תזכיר` |

## Pattern
- Two of the three issues are about names: one was kept in English and one was transliterated. The instruction asks to keep a name in English when it has no common Hebrew form, so these follow the rule. Oren would have translated them.
- Across all 200 translations, 24 keep some English words (`latin_text` flag). Most are names and terms (for example ASEAN, NBA, Uber, CSS). It is not checked how many of them Oren would have translated.
- The third issue is a single word choice.

## Found outside the 30 (not part of the hand check)
- `dolly-4926` (snake plants): Claude wrote an English note before the translation ("Snake plant in Hebrew: …") and then the correct Hebrew question. It is the only prompt flagged `too_long` or `added_line_breaks`. It was not fixed.
- `dolly-4116`: `מה הייתה הלאום של מורס` should be `מה היה הלאום` (found by Claude while reading the flagged rows).

## Automatic flags on all 200
`latin_text` 24, `question_mark_changed` 6, `missing_number` 5, `mostly_latin` 3, `too_long` 1, `added_line_breaks` 1. Most `question_mark_changed` flags come from English questions without a question mark that Claude translated as questions. Most `missing_number` flags come from numbers written as Hebrew words, for example `5` as `חמשת`.

## Limits
- 30 of 200 is a small sample. 3 of 30 does not give a precise error rate for all 200.
- One reviewer, with no second check.
- Claude Code does not expose temperature or seed, so a new run can give slightly different translations.
