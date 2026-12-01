# Model roles: summary for the joint decision

- Prepared: 2026-12-01, for Oren (by Oren's Claude)
- Status: **nothing here is decided.** Ido and Oren will decide together, with one Claude.
- Oren reports that Ido and Oren reached similar conclusions separately. Ido's latest conclusions were not in the repo when this was written, so this page does not include them. Ido can add them below before the talk.
- Details and sources: `docs/OPEN_QUESTIONS.md`. If this page and a later entry in `docs/DECISIONS.md` differ, the decision applies.

## Fixed requirements
- Several commercial generators, with a detectability score for each one (D-017).
- A test of whether a classifier trained on one generator works on another (D-006), so at least two generators are needed. The roadmap (c2) plans three.
- A fine-tuned BERT classifier is the main judge (D-017). LLM judges without training are an additional method (D-005, f3).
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
| Role | A: closest to the pilot settings | B: each model family has one role |
|---|---|---|
| Translator | Claude, if a 10-prompt trial is good | Claude, if a 10-prompt trial is good |
| Generators | GPT and Gemini | GPT and a commercial model from another family, if one is available |
| LLM judges | GPT and Gemini | Gemini |
| Main drawback | GPT and Gemini also judge answers from their own families | A new model has to be found and added to the generation code |

- In both options the third generator still has to be chosen. If we use fewer than three, change the plan and check that it still meets the lecturer's requirements.
- In both options Claude is not a generator, and f3 changes (it now plans GPT and Claude as judges).
- Both options need a solution to the Gemini quota.
- Oren asked about GPT as the generator, Claude as the translator and Gemini as the judge (Claude's reading of a message that said "translator" twice). GPT alone does not meet the requirements above. Option B is the closest version that can meet them.
- Claude's recommendation is option A, because the generation code already supports GPT and Gemini, and c2 is due on 2026-12-04. Report the results for each judge and generator pair separately. This is not a decision.

## Decisions to make
1. Is Claude left out as a generator?
2. Which generators do we use (exact versions), is there a third one, and which are held out for the cross-generator test?
3. Who translates? Run the same 10-prompt trial first. If it is Claude, do we use the API or Claude Code, and which model version?
4. Which LLM judges do we use in f3, and how do we report a judge that shares a family with a generator or with the translator?
5. Which Gemini route do we use, who pays, and what is the spending limit?
6. Do we confirm the pilot settings in `configs/generation.yaml` (Ido's branch), the 67/67/66 task balance and the masculine singular form? Should Ido's `gpt-5-mini` deployment also stop automatic version upgrades?
7. Who does what next, and do the dates for b3, b5 and c2 change? b5 needs the b3 translations.

## Where the work is
- `oren/b3-translation`: the 200 sampled English prompts, translation code, instruction version 2, notebook and both trials. It includes Ido's b1 and b2 work. The 200 Hebrew translations do not exist yet.
- `ido/b4-generation`: generation code, pilot settings and the smoke run.
- Neither branch has been merged into `main`.

## Ido's conclusions
_To be added by Ido._

## After the talk
Add the agreed decisions to `docs/DECISIONS.md` and move the answered questions to Resolved. Update `docs/PROJECT.md`, `docs/PROGRESS.md`, and the roadmap board if tasks or dates change. Then mark this page as closed, with links to the decisions.
