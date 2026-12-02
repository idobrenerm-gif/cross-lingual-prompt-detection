# b3 translation review (hand check of 30 prompts)

- Date: 2026-12-02
- Translations: `data/processed/b3_translations.jsonl`, 200 prompts translated by Claude (`claude-opus-5-5`) through Claude Code on Ido's plan (D-026). All 200 have `status: ok`, the same settings hash (`48e11770e2ce071c`), and were translated on the first attempt.
- Reviewer: Oren, on the 30 `check_1` prompts (10 per task type). These prompts were drawn before any translation and were not used to write the instruction. Oren saw only the English and the Hebrew, without the automatic flags or Claude's notes.
- Sheet: `data/samples/b3_review_check_1.csv`. Oren wrote "good" or a comment for each row in chat, and Claude copied the comments into the sheet. Oren did not rate how serious each issue is, so the issue rows are marked `issue`. Claude chose `issue_type` from Oren's words.

## Result
| Task type | Good | With an issue |
|---|---|---|
| Open QA | 10 | 0 |
| Brainstorm | 9 | 1 |
| Short writing | 9 | 1 |
| **Total** | **28 of 30** | **2 of 30** |

No translation answered the prompt instead of translating it.

| Row | Prompt id | Issue (Oren) |
|---|---|---|
| 13 | `dolly-12407` | "East County" was written as `איסט קאונטי`; it should be `המחוז המזרחי` |
| 29 | `no_robots-096916c7…` | "Mention" should be `תציין`, not `תזכיר` |

## Pattern
- Row 3 (`dolly-10412`, `מה Nationwide עושה?`) was first marked as an issue. Oren then changed it to good, because Nationwide is a company and the rule keeps such names in English.
- Row 13 is a place name that was transliterated (`איסט קאונטי`) instead of translated. Claude checked all 200 translations for other place names: in the other three (North America, Mount Desert Island, Redwood National Park), the descriptive part was translated. So this looks like a single case. The instruction was not changed, because a change would mean translating all 200 again for one case. It stays as a known issue.
- Across all 200 translations, 24 keep some English words (`latin_text` flag). Most are names and terms (for example ASEAN, NBA, Uber, CSS). It is not checked how many of them Oren would have translated.
- The third issue is a single word choice.

## Found outside the 30 (not part of the hand check)
- `dolly-4926` (snake plants): Claude wrote an English note before the translation ("Snake plant in Hebrew: …") and then the correct Hebrew question. It was the only prompt flagged `too_long` or `added_line_breaks`. At Oren's request, this one prompt was translated again on 2026-12-02 with the same settings (`--redo`, on Oren's plan, Claude Code 2.1.322). The new translation is `מהם כמה מהסוגים הנפוצים של סנסיווריה?` and has no flags. The record keeps the old translation and the reason. No other record changed.
- `dolly-4116`: `מה הייתה הלאום של מורס` should be `מה היה הלאום` (found by Claude while reading the flagged rows). Not changed.

## Automatic flags on all 200
After the snake-plant prompt was translated again: `latin_text` 23, `question_mark_changed` 6, `missing_number` 5, `mostly_latin` 3. All 6 `question_mark_changed` flags are English prompts without a question mark whose translation has one. All 5 `missing_number` flags are numbers written as Hebrew words, for example `5` as `חמשת` and `1st` as `א'`.

## Limits
- 30 of 200 is a small sample. 3 of 30 does not give a precise error rate for all 200.
- One reviewer, with no second check.
- Claude Code does not expose temperature or seed, so a new run can give slightly different translations.
- 199 translations come from Ido's run (Claude Code 2.1.316) and 1 from Oren's re-translation (2.1.322). Each record saves its version.
