# Prompt sources: counts per category (task b1)

Filters: kept categories only, single turn, no attached context, prompt <= 300 chars, reference answer <= 500 chars, exact duplicates removed.

## Kept prompts per task type

| Task type | no_robots | dolly | Total |
|---|---|---|---|
| brainstorm | 125 | 1414 | 1539 |
| open_qa | 857 | 4234 | 5091 |
| short_writing | 1266 | 234 | 1500 |
| **Total** | | | **8130** |

## Review flags per task type

Flagged prompts are kept but marked; dropping them is decided in task c1. `language_specific`: English-only form constraints (rhyme, haiku, acrostic, letters, puns). `embedded_text`: carries a text or list to translate too. `reasoning`: asks to solve or calculate. A prompt can have several flags.

| Task type | Kept | language_specific | embedded_text | reasoning | Clean (no flag) |
|---|---|---|---|---|---|
| brainstorm | 1539 | 5 | 6 | 1 | 1527 |
| open_qa | 5091 | 14 | 27 | 14 | 5038 |
| short_writing | 1500 | 414 | 33 | 16 | 1050 |
| **Total** | **8130** | | | | **7615** |

## All categories

`ref<=N`: in-scope prompts (all filters except the reference-length one) whose reference answer has at most N characters.

| Source | Category | Task type | Total | Kept | Median ref chars | ref<=280 | ref<=500 | ref<=1000 |
|---|---|---|---|---|---|---|---|---|
| dolly | brainstorming | brainstorm | 1766 | 1414 | 214 | 1088 | 1417 | 1666 |
| dolly | classification | dropped | 2136 | 0 | 90 |  |  |  |
| dolly | closed_qa | dropped | 1773 | 0 | 105 |  |  |  |
| dolly | creative_writing | short_writing | 709 | 234 | 660 | 86 | 238 | 475 |
| dolly | general_qa | open_qa | 2191 | 1176 | 438 | 555 | 1237 | 1880 |
| dolly | information_extraction | dropped | 1506 | 0 | 118 |  |  |  |
| dolly | open_qa | open_qa | 3742 | 3058 | 160 | 2444 | 3105 | 3544 |
| dolly | summarization | dropped | 1188 | 0 | 322 |  |  |  |
| no_robots | Brainstorm | brainstorm | 1120 | 125 | 1073 | 36 | 125 | 478 |
| no_robots | Chat | dropped | 850 | 0 | 116 |  |  |  |
| no_robots | Classify | dropped | 350 | 0 | 116 |  |  |  |
| no_robots | Closed QA | dropped | 260 | 0 | 108 |  |  |  |
| no_robots | Coding | dropped | 350 | 0 | 656 |  |  |  |
| no_robots | Extract | dropped | 190 | 0 | 132 |  |  |  |
| no_robots | Generation | short_writing | 4560 | 1266 | 869 | 699 | 1266 | 2262 |
| no_robots | Open QA | open_qa | 1240 | 857 | 363 | 430 | 857 | 1173 |
| no_robots | Rewrite | dropped | 660 | 0 | 848 |  |  |  |
| no_robots | Summarize | dropped | 420 | 0 | 324 |  |  |  |
