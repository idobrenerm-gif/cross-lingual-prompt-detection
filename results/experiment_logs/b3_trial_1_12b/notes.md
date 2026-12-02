# Trial 1: DictaLM 3.0 Nemotron 12B (task b3)

- Date: 2026-12-01
- Run by Oren on Kaggle, CPU only (4 cores), instruction version 1, temperature 0.6, repo commit `76f1135`.
- Files: `b3_trial_12b.jsonl` (10 records with prompt, full messages, settings and output) and `b3_runs.jsonl`. Both are unchanged copies of the run output.
- These outputs are not used as translations.
- The 24B model was not run, so this trial does not compare the two candidates.
- Speed: about 1.6 output tokens per second. The translation step took about 10 minutes, including the model download.

## Review

Oren numbered the comments 1-9. Comments 4-9 match rows 5-10, because row 4 was skipped (the match was made from the content of each comment). Oren's comments are translated from Hebrew. The "Claude" column is not a human check.

| Row | Prompt | Type | Automatic flags | Oren | Claude |
|---|---|---|---|---|---|
| 1 | Who conquered Constantinople | open QA | none | Not how a question is asked in Hebrew ("מי שבסופו של דבר") | Agrees |
| 2 | Who founded Staples | open QA | none | Wrong tense: "מי מייסד" should be "מי ייסד" | Agrees; "סטפאלס" is also a wrong transliteration |
| 3 | Price of Alaska | open QA | none | Extra space in "ל רוסיה" | Agrees |
| 4 | Glass for body piercings | open QA | none | No comment yet | No problem found |
| 5 | Birthday party ideas | brainstorm | too_long, added_line_breaks | Looks like a translation of the response | The model answered the prompt |
| 6 | Slides about delta in the lakehouse | brainstorm | none | "Architecture" is not in the prompt; "לייקהאוס" should be "בית אגם" or something more accurate | Agrees that "architecture" was added. "Lakehouse" here is most likely the data platform term, so keep it in English and do not use "בית אגם". "Slide suggestions" also became ideas for presentations |
| 7 | Gifts for a teacher | brainstorm | none | Good | Adds a colon at the end |
| 8 | Facebook post for Maria | short writing | too_long | Looks like a translation of the output | The model answered the prompt |
| 9 | Emoji-only Twitter bio | short writing | none | Good | No serious problem found |
| 10 | Review of swimming goggles | short writing | latin_text, too_long | Looks like a translation of the output | The model answered the prompt |

## Findings

- The model answered 3 of the 10 prompts (rows 5, 8 and 10) instead of translating them. It was never asked to translate an answer.
- All 3 were instructions. Four of the 10 prompts are written as instructions; the fourth (row 7) was translated. The automatic `too_long` flag marked all 3.
- Likely cause: the request to translate was only in the system prompt, so the model treated the user message as a request to carry out. The second trial will show whether the fix works.
- The other problems are word order, tense, spacing, names, and added or changed meaning. They can also come from the model itself, not only from the instruction.

## Changes for trial 2

- The request to translate is repeated next to every prompt.
- Three example translations were added. Claude wrote them, Oren still has to check them, and they are not in the prompt pool.
- The rules on requests, tense, attached prefixes, names and technical terms were made more specific.
- Temperature changed from 0.6 to 0.2.
- The changes were made together, so trial 2 cannot show how much each one helped. Trial 2 uses the same 10 prompts that led to these changes, so it can look better than the full run. The 30 hand-check prompts (check_1) are separate.
