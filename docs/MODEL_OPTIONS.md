# Model options: brief for the joint decision (2026-12-01)

Prepared by Ido's Claude on 2026-12-01 for Ido and Oren's joint session. Nothing here is decided; the decisions go to `docs/DECISIONS.md` after the session. Facts marked "not checked" were not verified on our own accounts.

## What the lecturer asks (`docs/LECTURER_SPEC.md`)
- "Test several models (*ChatGPT, Anthropic, etc.)" and give "each model a number of cross-language prompting detectability".
- Judge: "join for chatGPT and antropic? or per generated model" — a choice, not a required comparison (open question on f4).
- So: at least two generators, each needs at least a test set in both conditions. Training data from the second generator is needed only if we train a joint or per-generator judge on it.

## What we learned today
- `gpt-5-mini` (Azure, pinned `2025-08-07`): smoke run 20/20 ok, 4-14 s per call. Works.
- `gemini-4-hydrogen` (AI Studio free tier): 1/20 ok. 503 "high demand", then the free-tier limit of 20 requests per day for this model. The pilot alone needs 400 requests.
- Tier match: `gpt-5-mini` is a mid-tier model; its closest Google match is Gemini Flash, not Flash-Lite (Flash-Lite is closer to `gpt-5-nano`). A weaker second generator makes per-model scores harder to compare (quality gap vs prompt-language trace).

## Candidate second / third generators

| Option | Access | Cost | Daily limit | Notes |
|---|---|---|---|---|
| Claude (lecturer's example) | Anthropic API | Paid only | n/a | Oren: leave out as a generator if it needs paid API |
| Gemini Flash | AI Studio | Free tier too small (a forum report: 20 RPD for Gemini 3.8 Flash); paid tier or Google AI Pro/Ultra credits (see open question) | not checked on our accounts | Fair tier match for `gpt-5-mini` |
| Gemini Flash-Lite | AI Studio | Free | unofficial source: 500 RPD for 3.1 Flash-Lite; not checked | Weaker than `gpt-5-mini` |
| Gemma 3 27B | AI Studio (same key) | Free | 14,400 RPD, 30 RPM, 15K TPM (Google rate-limit table) | Open weights (fully reproducible); weaker than `gpt-5-mini`; Google family |
| Qwen3 8B | Ollama on Ido's Mac (16 GB) | Free | none (local) | Different family (good for cross-generator); slower, weaker; needs Ollama in the README for h4; speed not measured |
| Non-OpenAI models sold by Azure (Mistral Large 3, DeepSeek V3.x, Llama, Grok) | Azure Foundry, student credit | From the USD 100 credit | Quota on the student subscription not checked (most models showed 0/0 on 2026-11-30) | Commercial, other families, same code path as GPT |

## Proposal to discuss (Ido's Claude)
1. Pilot (b5): `gpt-5-mini` only. It answers "is there a signal?" and does not wait for the other choices.
2. Check Azure quota for the non-OpenAI models first. If one has quota, it is the best second generator (commercial, other family, paid from credit).
3. Otherwise: Gemma 3 27B as the second generator (free, high limit).
4. Optional third generator for the cross-generator test: Qwen3 8B via Ollama.

## Decisions needed in the session
- Generators for c2 (and which are held out for the cross-generator test).
- Judge: joint, per generator, or train on one and test on the others (f4).
- Whether to pay for anything (Gemini Flash, Claude) under D-023.
- Translator and LLM judges (already open in `docs/OPEN_QUESTIONS.md`): no model family should have two roles.
