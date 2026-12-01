# Open Questions

Questions not yet decided, or waiting on one of us. When resolved, move to **Resolved** with a pointer to the decision (D-XXX).
Questions for the lecturer are also collected on the roadmap board ("Questions for the lecturer").

Format: `- [YYYY-MM-DD, raised by Name] Question — context / owner`

## Open
- [2026-12-01, Ido] Gemini route for the pilot and the full data: the AI Studio free tier allows only 20 requests per day for `gemini-4-hydrogen`, and the pilot needs 400 (smoke run, task b4). Options: turn on billing for the AI Studio project (paid tier), use a Gemini model with a larger free daily limit, or use Vertex AI with Google Cloud trial credit. Each of us pays for our own keys (D-023). — owner: both
- [2026-12-01, Ido] Pilot generation settings (task b4, `configs/generation.yaml`): generators `gpt-5-mini` and `gemini-4-hydrogen` only (Claude waits for the Claude question); each model's default sampling pinned explicitly (`gpt-5-mini` accepts no temperature, so `reasoning_effort: medium`; Gemini temperature 1.0, thinking level high, fixed seed); one answer per prompt, condition and generator; synchronous calls in the pilot, batch APIs for c2. Chosen by Ido; Oren to confirm. — owner: Oren
- [2026-11-30, Ido] Drop the flagged prompts in `data/processed/prompt_candidates.jsonl` when building the final list (c1)? Flags: English-only form constraints (rhyme, haiku, acrostic; 433 prompts), embedded text to translate (66), reasoning (31). Ido suggests dropping all flagged prompts (7,615 remain). Also: drop time-sensitive prompts ("current", "today"), whose answers depend on each model's knowledge cutoff? — owner: Oren Pilot only (Oren, 2026-12-01): b3 drops all flagged prompts and the 106 unflagged prompts that match a simple time-word filter; the final list (c1) is still open.
- [2026-11-30, Ido] Task balance: open QA dominates the pool (5,091 vs 1,539 brainstorm and 1,500 short writing), and most brainstorm prompts are from Dolly. Sample equal numbers per task type for the pilot and the final list? — owner: both Oren proposes for the pilot (2026-12-01): 67 open QA, 67 brainstorm, 66 short writing; the b3 sample uses this. Waiting for Ido; the final list is still open.
- [2026-11-27, Ido] Oren to confirm D-017 (lecturer's spec), D-018 (roadmap board) and the proposed task split in `docs/ROADMAP.md` (Ido: generation pipeline, models, statistics; Oren: prompt datasets, translation QA, EDA, literature review, slide assembly). — owner: Oren
- [2026-11-30, Ido] Azure for Students has quota only for some GPT models (e.g. `gpt-5-mini` yes, `gpt-5.4-mini` no). Request more quota, or limit the GPT generator to models with quota? Part of the generator question below. — owner: Ido
- [2026-11-27, Ido] Which generators exactly (e.g. GPT, Claude, Gemini; which pinned versions), and which ones are held out for the cross-generator test? Decide after the pilot. — owner: Ido
- [2026-11-27, Ido] Which LLM translates the prompts into Hebrew? It should not be one of the generators, to limit translationese shared with the outputs. Oren proposes DictaLM 3.0 (2026-12-01): open weights, built for Hebrew, can be pinned, and not from the GPT, Gemini or Claude families. Candidates: 24B Thinking (Apache 2.0, based on Mistral Small 3.1) and Nemotron 12B Instruct (NVIDIA Open Model License, based on NVIDIA Nemotron Nano v2). Choose one after both translate the same 10 trial prompts. If it is adopted, avoid a generator from the same base family (Mistral or Nemotron). Claude was not used because it is still a possible generator and a planned judge (f3). Update (Oren, 2026-12-01): in the first 12B trial, 3 of 10 prompts were answered instead of translated. The instruction was changed and 12B will be tried again; 24B still needs a GPU. The new instruction has three example translations written by Claude, so Claude has a small influence on the translation style even though it is not the translator. After trial 2 (2026-12-01): 12B improved, but by Claude's reading 3 of 10 translations still have serious problems (Oren has not reviewed them yet). Options suggested by Claude: (a) try a stronger non-GPT model on Oren's Azure account, if one is available on the student subscription, its version can be pinned, and its model family is not used as a generator; (b) wait for a GPU and try 24B. Oren agreed with the trial 2 notes (2026-12-01). Option (c), after Oren asked about it: translate with Claude, only if we both decide that Claude is not a generator. Claude is also planned as a judge (f3), so it would judge outputs whose Hebrew prompts it translated: replace it as a judge, or state this as a limitation. Claude can run from a script through the paid API (a fixed model ID, settings saved) or through Claude Code on Oren's computer (no API key, but a less controlled setup). Not agreed yet. — owner: both (waiting for Ido)
- [2026-12-01, Oren] Form of address in the Hebrew prompts: masculine singular for the assistant (e.g. "כתוב", "הסבר"), to match the length instruction (D-022). The trial instruction also uses the masculine singular for the writer when their gender is not stated (added by Claude, to be checked in the trial). — owner: Ido to confirm
- [2026-11-27, Ido] Add a control arm of prompts written natively in Hebrew, to test whether the classifier detects translationese rather than cross-lingual prompting? Ask the lecturer. — owner: both
- [2026-11-27, Ido] Dataset size per (generator, condition) cell; target about 1,500 source prompts, final number after the pilot. — owner: both
- [2026-11-27, Ido] Which additional source language beyond English (lecturer's variation list)? Candidates: Russian, Arabic. — owner: Oren
- [2026-11-06, Ido] Which small LLM for LoRA, and which LLMs as zero-shot / few-shot judges? — owner: Ido
- [2026-11-11, Ido] Related work: at least 3 recent, well-cited papers (prompt-language effects on LLM output, translationese detection, AI-text detection / attribution). — owner: Oren
- [2026-11-27, Ido] Confirm the GitHub submission date (2027-01-27) on Moodle. — owner: Oren

- [2026-12-01, Oren] Turn off automatic model version upgrades on Ido's `gpt-5-mini` deployment too, before generating data? Foundry's default on Oren's deployment was to upgrade when a new default version becomes available, which could change the model mid-project; Oren opted out (`docs/SETUP.md`). Ido's setting is not known. — owner: Ido
- [2026-11-30, Ido] Claude is not covered by any free or student route (Claude in Microsoft Foundry is unavailable on Azure for Students). Pay for Anthropic credits, or replace the third generator with a model paid from the Azure student credit (Microsoft-sold Foundry models)? Decide with the generator question after the pilot. — owner: both
- [2026-11-30, Ido] Which LICENSE for the repo (required by the submission guide; e.g. MIT)? — owner: both

## Resolved
- [2026-11-30, Ido] Each of us creates and pays for our own API keys (no course budget). — Confirmed by Oren on 2026-12-01 (D-023).
- [2026-11-30, Ido] Confirm the prompt sources and filters from task b1. — Confirmed by Oren on 2026-12-01 (D-021).
- [2026-11-30, Ido] Confirm the fixed prompt wording from task b2. — Confirmed by Oren on 2026-12-01 (D-022).
- [2026-11-27, Ido] Exact suffix wording and the tweet-length instruction. — Hand-tested in task b2 (2026-11-30); the proposed wording now waits for Oren's confirmation (open question above).
- [2026-11-27, Ido] Set up the scheduled task for status sync and deadline emails. — Done: runs daily at 07:41 Israel time (D-018).
- [2026-11-11, Ido] How are prompts translated into the other 7 languages? — Replaced by the translation question above; the 8-language design was dropped (D-017).
- [2026-11-11, Ido] How do we keep content identical across prompt languages? — Resolved by the paired design: each source prompt appears in both conditions (D-017).
- [2026-11-11, Ido] How do we handle outputs that contain words or script from the prompt language? — Filter non-Hebrew outputs, log the rate per generator, and measure the remaining trivial signal with the artifacts-only baseline (D-017, `docs/PROJECT.md`).
- [2026-11-11, Ido] Which text genres, and how long? — Short, tweet-like answers to prompts from existing datasets (D-017).
- [2026-11-11, Ido] Additional research questions (cross-language generalization, language distance)? — Replaced by the lecturer's variation list (D-017).
- [2026-11-11, Ido] Run a small pilot first? — Yes: it is the first data task in `docs/ROADMAP.md`.
- [2026-11-06, Ido] Measures for synthetic data quality? — Covered by the EDA checklist in `docs/ROADMAP.md` (sanity, coverage, variability, label quality, leakage, balance, difficulty).
- [2026-11-11, Ido] Speaker split for the new proposal presentation. — No new presentation; the deck is updated in place (D-019).
- [2026-11-06, Ido] Is there an existing dataset of authentic Hebrew social-media posts? — Dropped (D-012, D-015).
- [2026-11-06, Ido] Which generator LLMs for the impostor class? — Replaced by the generator question above (D-012).
- [2026-11-06, Ido] Include the machine-translated Hebrew extension? — Dropped with v1 (D-012).
- [2026-11-06, Ido] How is an "account" defined? — Dropped: text-level only (D-012).
- [2026-11-06, Ido] Sources for current solutions (v1 slide 1). — Replaced by the related-work question above (D-012).
- [2026-11-06, Ido] Speaker split for the v1 proposal presentation. — Done (D-012).
