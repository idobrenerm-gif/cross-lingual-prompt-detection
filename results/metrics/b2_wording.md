# Task b2: hand test of the "answer in Hebrew" wording

Run by Ido (with Claude driving the browser) on 2026-11-30. Every prompt was sent once, in a fresh chat, as a single user message.

## Setup

| Item | Value |
|---|---|
| Prompts | 10 unflagged prompts from the b1 pool (`data/processed/prompt_candidates.jsonl`), stratified: 4 open QA, 3 brainstorm, 3 short writing; `random.Random(20261130)` over each task type's pool sorted by (source, source_id) |
| Hebrew prompts | Translated by Claude for this pilot only; not the b3 translation |
| GPT | `gpt-5-mini` Azure deployment (model `gpt-5-mini-2025-08-07`), Azure AI Foundry playground, system prompt removed, web search tool removed, default parameters |
| Gemini | `gemini-4-hydrogen`, Google AI Studio playground, no system instructions, grounding off, default settings (thinking level High) |
| Text capture | Rendered text read from the page; list markers rebuilt from the HTML (`1.` / `-`), so list numbering style may differ slightly from the raw output |

## Round A: choosing the wording (3 prompts x both models)

Prompts: largest animal (open QA), first-date ideas (brainstorm), poem about painting a wall (short writing). All in English with the suffix. Data: `data/samples/b2_wording_candidates.jsonl`.

| Variant | Result |
|---|---|
| Suffix `Answer in Hebrew.` / `Respond in Hebrew.` / `Write your answer in Hebrew.` | No visible difference: both models answered fully in Hebrew, with no preamble and no English sentence |
| Length `Keep the answer under 280 characters.` | Answers stay short (about 100 to 200 characters) and keep the task's form (lists stay lists, poems stay poems) |
| Length `Keep it to the length of a tweet (up to 280 characters).` | Gemini added emojis to 2 of 3 answers (tweet style), which would be a style cue unrelated to the prompt language |
| Length `Answer in 1-2 sentences.` | Gemini turned the list and the poem into prose; GPT ignored it for the list. Changes the task, so rejected |

Chosen: suffix `Answer in Hebrew.` (shortest; the lecturer's own example) and length `Keep the answer under 280 characters.` in both conditions (Hebrew version: `שמור על התשובה מתחת ל-280 תווים.`). Stored in `configs/prompt_template.yaml`.

One GPT run in round A was discarded: the input box still held the previous prompt, so the model answered both. It was re-run in a fresh chat; every later run checks that the sent message equals the prompt.

## Round B: the fixed wording (10 prompts x 2 conditions x 2 models = 40 samples)

Data: `data/samples/b2_manual_runs.jsonl` (prompt text, model, interface, response and simple features per sample).

| Model | Condition | n | Median chars | Max chars | Over 280 | Any Latin letters | Emoji | Preamble |
|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | Hebrew prompt | 10 | 159 | 195 | 0 | 3 | 0 | 0 |
| gpt-5-mini | English + suffix | 10 | 145 | 202 | 0 | 5 | 0 | 0 |
| gemini-4-hydrogen | Hebrew prompt | 10 | 208 | 239 | 0 | 2 | 0 | 0 |
| gemini-4-hydrogen | English + suffix | 10 | 193 | 251 | 0 | 2 | 0 | 0 |

## Observations

- All 40 answers are in Hebrew, under 280 characters, with no "Here is the answer in Hebrew" preamble.
- Latin script appears in both conditions, mostly for named entities (Pegasus, NSO, FBI, Washington sites). GPT adds English names or scientific names in parentheses (`Balaenoptera musculus`, `Khal Drogo`) a bit more often with the English prompt (5 vs 3 of 10). This is the kind of trivial cue the artifacts-only baseline should measure.
- GPT answers are shorter than Gemini's in both conditions; the gap between models is larger than the gap between conditions.
- Time-sensitive content: Gemini's Hebrew-prompt answer on WhatsApp spyware cites a 2025 event. Supports dropping time-sensitive prompts in c1.
- Gemini failures in this session: two empty responses and one "internal error"; each was re-run once in a fresh chat. b4 must retry on empty or error responses and log them.
- Source prompts without final punctuation ("What is the largest animal in the world") read badly once instructions are appended. In this pilot a "." was added before the appended instructions; b4 should do the same.

## Open points

- The wording is Ido's choice and needs Oren's confirmation (`docs/OPEN_QUESTIONS.md`).
- Claude was not tested (no Anthropic key yet).
- The Hebrew prompts here are pilot translations, so the translationese question is not tested yet.
