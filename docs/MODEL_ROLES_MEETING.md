# Model roles: summary for the joint decision

- Prepared: 2026-12-01, for Oren (by Oren's Claude). Updated the same day after reading `docs/LECTURER_SPEC.md` and `docs/MODEL_OPTIONS.md` (by Ido's Claude).
- **Start here**, then read `docs/MODEL_OPTIONS.md` for the cost and limits of each generator option.
- Status: **nothing here is decided.** Ido and Oren will decide together, with one Claude.
- Oren reports that Ido and Oren reached similar conclusions separately.
- Details and sources: `docs/OPEN_QUESTIONS.md`. If this page and a later entry in `docs/DECISIONS.md` differ, the decision applies.

## Fixed requirements
- The lecturer asks for "several models (*ChatGPT, Anthropic, etc.)" and a detectability number for each one (`docs/LECTURER_SPEC.md`). The text does not say "commercial" and does not name Google. D-017 does say "commercial", so if we choose an open model as a generator, we need a new decision that updates D-017.
- A test of whether a classifier trained on one generator works on another (D-006), so at least two generators are needed. The roadmap (c2) plans three; this number is our plan, not the lecturer's text.
- A fine-tuned BERT classifier is the main judge (D-017). The lecturer asks whether to train it on all generators together or one per generator, and does not ask for both. We had planned to compare both (f4). LLM judges without training are an additional method (D-005, f3).
- Each of us pays for our own API keys (D-023).

## What we know
| Model | Findings |
|---|---|
| DictaLM 3.0 12B | Ran on a Kaggle CPU. Trial 1: 3 of 10 prompts were answered instead of translated. Trial 2 (new instruction, same 10 prompts): better, but 3 of 10 translations still have serious problems. These are Claude's notes; Oren read them and agreed, so it was not an independent review. Results: `results/experiment_logs/b3_trial_1_12b/` and `b3_trial_2_12b/` on branch `oren/b3-translation`. |
| DictaLM 3.0 24B | Not run. Oren's Kaggle GPU session did not start after almost 4 hours. |
| GPT | `gpt-5-mini` works through Azure. In Ido's smoke run, 20 of 20 calls worked. |
| Gemini | `gemini-4-hydrogen` through the free API: 20 requests per day, and the pilot needs 400. Google AI Pro and Ultra plans may include monthly API credits (billing setup and a prepayment needed). Not checked on an account, and the cost of our runs is not known. |
| Claude | No free or student API route found. Claude Code can run from a script with a Claude plan login, but this is less reproducible than the API. No translation trial with Claude yet. |
| Other models on Azure | Not checked: which models a student subscription can use, their price, and whether their versions can be pinned. |

## Options
A and B are from Oren's Claude. The proposal from Ido's Claude is below.

| Role | A: closest to the pilot settings | B: each model family has one role |
|---|---|---|
| Translator | Claude, if a 10-prompt trial is good | Claude, if a 10-prompt trial is good |
| Generators | GPT and Gemini | GPT and a commercial model from another family, if one is available |
| LLM judges | GPT and Gemini | Gemini |
| Main drawback | GPT and Gemini also judge answers from their own families | A new model has to be found and added to the generation code |

- A and B do not name a third generator. If we use only two, update c2 and check the roadmap requirements.
- In both options Claude is not a generator, and f3 changes (it now plans GPT and Claude as judges).
- A and B need a solution to the Gemini quota.
- Oren asked about GPT as the generator, Claude as the translator and Gemini as the judge (Claude's reading of a message that said "translator" twice). GPT alone does not meet the requirements above. Option B is the closest version that can meet them. An open model from a family with no other role could also work, if D-017 is updated.
- First recommendation from Oren's Claude: option A, because the generation code already supports GPT and Gemini. This was written before reading Ido's document. See the updated recommendation below.

### Proposal from Ido's Claude (`docs/MODEL_OPTIONS.md`)
1. Run the pilot (b5) with `gpt-5-mini` only, so it does not wait for the other choices.
2. Check the Azure quota for non-OpenAI models. If one has quota, use it as the second generator.
3. Otherwise, use Gemma 3 27B as the second generator (free; the limits were not checked on our accounts).
4. Optional third generator: Qwen3 8B, run locally.

It also says that no model family should have two roles.

### Where the two documents agree and differ
- **Both support** using `gpt-5-mini` and checking for a non-OpenAI model on Azure. This fits option B.
- **Option A conflicts** with the rule that no model family has two roles, because GPT and Gemini would also be judges.
- **Gemma and Gemini are both Google models.** If Gemma is a generator and Gemini is a judge, Google has two roles.
- **Gemma and Qwen are open models,** so D-017 would need an update. If Claude translates, Claude cannot also be a generator or a judge under this rule.
- **Updated recommendation from Oren's Claude (not a decision):** run the pilot with `gpt-5-mini` only and check Azure first. If there is a suitable model, use option B. If not, choose the second generator and the judge together, so that they come from different families. The pilot still needs the b3 translations. With one generator it can look for a signal, but it cannot test transfer between generators.

## Decisions to make
1. Is Claude left out as a generator? Do we adopt the rule that no model family has two roles?
2. Which generators do we use (exact versions), is there a third one, and which are held out for the cross-generator test? Do we allow open models (update D-017)? Is the pilot run with `gpt-5-mini` only?
3. Who translates? Run the same 10-prompt trial first. If it is Claude, do we use the API or Claude Code, and which model version?
4. Which LLM judges do we use in f3, and how do we report a judge that shares a family with a generator or with the translator?
5. Do we use Gemini at all? If so, which route do we use, who pays, and what is the spending limit?
6. Do we confirm the pilot settings in `configs/generation.yaml` (Ido's branch), the 67/67/66 task balance and the masculine singular form? Should Ido's `gpt-5-mini` deployment also stop automatic version upgrades?
7. Do we train the BERT judge on all generators together, train one per generator, compare both, or train on one generator and test on the others (f4)?
8. Who does what next, and do the dates for b3, b5 and c2 change? b5 needs the b3 translations.

## Where the work is
- `oren/b3-translation`: the 200 sampled English prompts, translation code, instruction version 2, notebook and both trials. It includes Ido's b1 and b2 work. The 200 Hebrew translations do not exist yet.
- `ido/b4-generation`: generation code, pilot settings and the smoke run.
- Neither branch has been merged into `main`. In a trial merge on 2026-12-01 (nothing was changed), each one merged into `main` without conflicts, and they also merged with each other without conflicts. This does not test that the combined code works.
- An open pull request covers only b1 (`ido/prompt-sources`): https://github.com/idobrenerm-gif/hebrew-prompt-language-detection/pull/2
- Suggested merge order, after Ido and Oren agree: b1 (the open pull request), b2, b4, and then b3 when it is finished.

## Ido's conclusions
See `docs/MODEL_OPTIONS.md`. Ido's Claude wrote it as a proposal for the talk, not as final conclusions. The summary above was written by Oren's Claude. Ido can correct it or add to it here.

## After the talk
Add the agreed decisions to `docs/DECISIONS.md` and move the answered questions to Resolved. Update `docs/PROJECT.md`, `docs/PROGRESS.md`, and the roadmap board if tasks or dates change. Then mark this page as closed, with links to the decisions.
