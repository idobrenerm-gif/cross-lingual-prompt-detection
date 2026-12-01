# Open Questions

Questions not yet decided, or waiting on one of us. When resolved, move to **Resolved** with a pointer to the decision (D-XXX).
Questions for the lecturer are also collected on the roadmap board ("Questions for the lecturer").

Format: `- [YYYY-MM-DD, raised by Name] Question — context / owner`

## Open
- [2026-11-30, Ido] Confirm the prompt sources and filters from task b1: no_robots + Dolly; kept categories (open QA, brainstorm, short writing); prompt <= 300 characters; human reference answer <= 500 characters. Details: `docs/PROGRESS.md` (2026-11-30, b1) and `results/metrics/prompt_sources_counts.md`. Becomes a decision once Oren agrees. — owner: Oren
- [2026-11-30, Ido] Drop the flagged prompts in `data/processed/prompt_candidates.jsonl` when building the final list (c1)? Flags: English-only form constraints (rhyme, haiku, acrostic; 433 prompts), embedded text to translate (66), reasoning (31). Ido suggests dropping all flagged prompts (7,615 remain). Also: drop time-sensitive prompts ("current", "today"), whose answers depend on each model's knowledge cutoff? — owner: Oren
- [2026-11-30, Ido] Task balance: open QA dominates the pool (5,091 vs 1,539 brainstorm and 1,500 short writing), and most brainstorm prompts are from Dolly. Sample equal numbers per task type for the pilot and the final list? — owner: both
- [2026-11-27, Ido] Oren to confirm D-017 (lecturer's spec), D-018 (roadmap board) and the proposed task split in `docs/ROADMAP.md` (Ido: generation pipeline, models, statistics; Oren: prompt datasets, translation QA, EDA, literature review, slide assembly). — owner: Oren
- [2026-11-30, Ido] Azure for Students has quota only for some GPT models (e.g. `gpt-5-mini` yes, `gpt-5.4-mini` no). Request more quota, or limit the GPT generator to models with quota? Part of the generator question below. — owner: Ido
- [2026-11-27, Ido] Which generators exactly (e.g. GPT, Claude, Gemini; which pinned versions), and which ones are held out for the cross-generator test? Decide after the pilot. — owner: Ido
- [2026-11-27, Ido] Which LLM translates the prompts into Hebrew? It should not be one of the generators, to limit translationese shared with the outputs. — owner: Oren
- [2026-11-27, Ido] Add a control arm of prompts written natively in Hebrew, to test whether the classifier detects translationese rather than cross-lingual prompting? Ask the lecturer. — owner: both
- [2026-11-30, Ido] Confirm the fixed prompt wording from task b2: English condition ends with `Keep the answer under 280 characters. Answer in Hebrew.`; Hebrew condition ends with the Hebrew length instruction only (`configs/prompt_template.yaml`, evidence in `results/metrics/b2_wording.md`). Becomes a decision once Oren agrees. — owner: Oren
- [2026-11-27, Ido] Dataset size per (generator, condition) cell; target about 1,500 source prompts, final number after the pilot. — owner: both
- [2026-11-27, Ido] Which additional source language beyond English (lecturer's variation list)? Candidates: Russian, Arabic. — owner: Oren
- [2026-11-06, Ido] Which small LLM for LoRA, and which LLMs as zero-shot / few-shot judges? — owner: Ido
- [2026-11-11, Ido] Related work: at least 3 recent, well-cited papers (prompt-language effects on LLM output, translationese detection, AI-text detection / attribution). — owner: Oren
- [2026-11-27, Ido] Confirm the GitHub submission date (2027-01-27) on Moodle. — owner: Oren

- [2026-11-30, Ido] Each of us creates and pays for our own API keys (no course budget). Ido proposes this; Oren to confirm. — owner: Oren
- [2026-11-30, Ido] Claude is not covered by any free or student route (Claude in Microsoft Foundry is unavailable on Azure for Students). Pay for Anthropic credits, or replace the third generator with a model paid from the Azure student credit (Microsoft-sold Foundry models)? Decide with the generator question after the pilot. — owner: both
- [2026-11-30, Ido] Which LICENSE for the repo (required by the submission guide; e.g. MIT)? — owner: both

## Resolved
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
