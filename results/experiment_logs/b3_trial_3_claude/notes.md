# Trial 3: Claude through Claude Code (task b3)

- Date: 2026-12-02
- Run by Claude on Oren's computer, at Oren's request, with Oren's Claude plan (D-026).
- Model: `claude-opus-5-5`, effort `medium`. Claude Code reported version `2.1.322` and the same model for every prompt.
- Instruction: version 2, with the examples in the system prompt. Repo commit `1bea96c`.
- Same 10 prompts as trials 1 and 2, which were also used to write the instruction. So this is not an independent test, and the full run can look worse.
- File: `b3_trial_claude.jsonl`. Each record holds the prompt, full messages, settings, Claude Code's reply details and the automatic checks.
- Every prompt was translated on the first attempt. The run took about 51 seconds.
- Automatic flags: `latin_text` on 2 prompts. Both are names that were kept in English (Staples; Delta and Lakehouse).
- Oren read the 10 translations next to Claude's notes and approved them on 2026-12-02, without comments on single rows. The instruction stays as it is for the full run, including rows 8 and 10.
- The notes below are Claude's and are not a human check.

| Row | Prompt | Claude's notes (not a human check) |
|---|---|---|
| 1 | Who conquered Constantinople | Natural question |
| 2 | Who founded Staples | The company name was kept in English. The rule allows this when there is no common Hebrew form; "סטייפלס" would also be acceptable |
| 3 | Price of Alaska | Natural; all the meaning is kept |
| 4 | Glass for body piercings | The word "body" was left out. The meaning is almost the same |
| 5 | Birthday party ideas | Translated, not answered |
| 6 | Slides about Delta in the Lakehouse | The terms were kept in English, as the rules ask; "slide suggestions" is correct |
| 7 | Gifts for a teacher | "תחשוב" is everyday Hebrew; "חשוב" is more formal |
| 8 | Facebook post for Maria | Translated as an instruction. "כאילו אתה אמא" follows the masculine rule but sounds odd, because a mother is female |
| 9 | Emoji-only Twitter bio | Natural |
| 10 | Review of swimming goggles | Translated as an instruction. The product name was translated into Hebrew, and "רצועת" (strap) was added; the English says only "adjustable silicone" |

## Compared with the 12B trials
In trial 2 (12B), 3 of 10 translations had serious problems (rows 6, 8 and 10). Here, by Claude's reading, none of the 10 has a serious problem. Smaller issues remain in rows 4, 8 and 10.
