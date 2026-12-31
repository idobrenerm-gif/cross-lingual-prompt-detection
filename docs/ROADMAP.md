# Roadmap

Project plan (D-018, restructured 2026-11-27). Shared board (Hebrew): https://claude.ai/artifact/7SyTp7t47UyKH3HaHdjkUh . Tasks are checked off on the board; status is mirrored here daily by a scheduled task.
Every check below comes from the lecturer's guides (https://www.apartsin.com/teaching/guides/index.html#section-about-genai-llm-courses), the course template (lecture 1023) and the lecturer's spec of 2026-11-27.

## Milestones

| Milestone | Date |
|---|---|
| Proposal presentation | 2026-11-11 |
| Interim presentation | 2026-12-16 |
| Final presentation | 2027-01-13 |
| GitHub submission | 2027-01-27 |

## Phases

| Phase | Dates | Leads to |
|---|---|---|
| Getting started | 2026-11-28 to 2026-11-30 | interim |
| Pilot | 2026-11-29 to 2026-12-02 | interim |
| Building the dataset | 2026-12-02 to 2026-12-05 | interim |
| Analysis and first models | 2026-12-04 to 2026-12-07 | interim |
| Interim presentation | 2026-12-04 to 2026-12-27 | interim |
| Models and experiments | 2026-12-10 to 2027-01-05 | final |
| Final presentation | 2027-01-06 to 2027-01-13 | final |
| Repository submission | 2027-01-14 to 2027-01-27 | repo |

## What the lecturer checks

| Milestone | Check | Covered by tasks |
|---|---|---|
| interim | Project review and what changed since the proposal | Write slide 1: the project and what changed |
| interim | At least 3 recent papers in a comparison table | Find 3 related papers; Build the paper comparison table |
| interim | How the data was generated | Choose the prompt sources; Hand-test the "answer in Hebrew" wording; Translate 200 prompts and hand-check 30; Write the generation script that logs everything; Build and translate the final prompt list |
| interim | Dataset exists with sizes, labels and splits | Generate all answers with three models; Clean the answers and split train/test; Write the dataset description |
| interim | Data analysis (EDA) with interpretation | Data analysis: counts, lengths, differences; Data analysis: diversity |
| interim | At least one credible baseline with results | Run two simple baseline models; Build the data and results slides |
| interim | Errors grouped by cause with examples | Read 30 errors and group them by cause |
| interim | Trained model in progress | First DictaBERT run |
| interim | Completion plan table | Build the plan slide |
| interim | Updated proposal deck reviewed and in the repo | Run the updated proposal deck through the lecturer's bot |
| interim | Registered in the course project sheet | Confirm registration and submission date on Moodle |
| interim | Bot review and timed rehearsal | Assemble the deck with a pipeline diagram; Bot review and a timed rehearsal |
| interim | After presenting: fixes and PPT/PDF uploaded | Fix after feedback and upload the deck |
| final | Clear final project definition | Slides 1-2: definition, achievements, novelty |
| final | Achievements vs future work, and novelty | Slides 1-2: definition, achievements, novelty |
| final | Reproducible methodology incl. failed attempts | Slides 3-4: methodology and results; Check the result is not trivial; repeat runs |
| final | At least 3 methods incl. fine-tuned and zero/few-shot | Compute perplexity per answer and test whether it separates E from H; Close DictaBERT as a comparison model (3 seeds); Train Qwen with DPO-like training (LoRA); Test Gemini as an LLM judge without training |
| final | Lecturer's interim feedback: perplexity and DPO-like training | Compute perplexity per answer and test whether it separates E from H; Train Qwen with DPO-like training (LoRA) |
| final | Detectability score per model with statistical tests | Statistical tests and a detectability score per model |
| final | Joint vs per-model classifier, cross-model transfer | DPO model: joint vs per generator, with a score per generator; Test transfer across generator models |
| final | Lecturer's variations: placement and another language | Variations: instruction placement, another source language |
| final | Captioned graphs with best, baseline and variance | Final figures and tables; Freeze all results in files |
| final | Conclusions, error analysis, next steps | Slide 5: conclusions; Error analysis by task type |
| final | Bot review and rehearsals | Bot review and two timed rehearsals |
| repo | Folder structure and environment files | Organize folders and install files |
| repo | README with all required sections and figures | README part 1: motivation, task, data; README part 2: models, results, how to run |
| repo | Reproducible from scratch | Write the generation script that logs everything; Reproduce everything from a clean environment |
| repo | Consistent numbers and all three decks | Freeze all results in files; Check numbers match and all decks are there |
| repo | No secrets, contributions, bot check | Set up API keys and prepare the repo for code; Final check: secrets, contributions, bot |

## Tasks

Dates and tasks e8 to g4 follow the board as updated on 2026-12-26 after the lecturer's interim feedback. They were confirmed on 2026-12-30 (D-048).

Status: `todo` / `done`.

| ID | Status | Owner | Due | Phase | Task |
|---|---|---|---|---|---|
| a1 | done | Oren | 2026-11-29 | Getting started | Review the plan and confirm the task split |
| a2 | done | Ido | 2026-11-30 | Getting started | Run the updated proposal deck through the lecturer's bot |
| a3 | done | Oren | 2026-11-30 | Getting started | Confirm registration and submission date on Moodle |
| a4 | done | Ido | 2026-11-29 | Getting started | Set up API keys and prepare the repo for code |
| a5 | done | Oren | 2026-12-02 | Getting started | Set up your own API keys (Oren) |
| b1 | done | Ido | 2026-11-30 | Pilot | Choose the prompt sources |
| b2 | done | Ido | 2026-11-30 | Pilot | Hand-test the "answer in Hebrew" wording |
| b3 | done | Oren | 2026-12-01 | Pilot | Translate 200 prompts and hand-check 30 |
| b4 | done | Ido | 2026-12-01 | Pilot | Write the generation script that logs everything |
| b5 | done | Ido | 2026-12-01 | Pilot | Run the pilot and check for a signal |
| b6 | done | Both | 2026-12-02 | Pilot | Decide next steps from the pilot |
| b7 | done | Ido | 2026-12-02 | Pilot | Choose the second generator (smoke tests of 20 free models; Nemotron 3.5 Super chosen, D-031) |
| b8 | done | Ido | 2026-12-02 | Pilot | Smoke-test more free candidates (NVIDIA, Cloudflare; folded into b7) |
| c1 | done | Oren | 2026-12-03 | Building the dataset | Build and translate the final prompt list |
| c2 | done | Ido | 2026-12-04 | Building the dataset | Generate all answers with two models (gpt-5-mini, Nemotron 3.5 Super) |
| c3 | done | Ido | 2026-12-05 | Building the dataset | Clean the answers and split train/test |
| c4 | done | Oren | 2026-12-05 | Building the dataset | Write the dataset description |
| d1 | done | Oren | 2026-12-06 | Analysis and first models | Data analysis: counts, lengths, differences |
| d2 | done | Oren | 2026-12-06 | Analysis and first models | Data analysis: diversity |
| d3 | done | Ido | 2026-12-06 | Analysis and first models | Run two simple baseline models |
| d4 | done | Ido | 2026-12-07 | Analysis and first models | First DictaBERT run |
| d5 | done | Both | 2026-12-07 | Analysis and first models | Read 30 errors and group them by cause |
| e1 | done | Oren | 2026-12-04 | Interim presentation | Find 3 related papers |
| e2 | done | Oren | 2026-12-06 | Interim presentation | Build the paper comparison table |
| e3 | done | Ido | 2026-12-07 | Interim presentation | Write slide 1: the project and what changed |
| e4 | done | Ido | 2026-12-07 | Interim presentation | Build the data and results slides |
| e5 | done | Ido | 2026-12-07 | Interim presentation | Build the plan slide |
| e6 | done | Ido | 2026-12-08 | Interim presentation | Assemble the deck with a pipeline diagram |
| e7 | done | Both | 2026-12-08 | Interim presentation | Bot review and a timed rehearsal |
| e8 | done | Both | 2026-12-16 | Interim presentation | Interim presentation (Zoom) |
| e9 | done | Oren | 2026-12-27 | Interim presentation | Fix after feedback and upload the deck |
| f1 | done | Ido | 2026-12-29 | Models and experiments | Close DictaBERT as a comparison model (3 seeds) |
| f2 | done | Ido | 2026-12-31 | Models and experiments | Train Qwen with DPO-like training (LoRA) |
| f3 | done | Oren | 2026-12-29 | Models and experiments | Test Gemini as an LLM judge without training |
| f4 | done | Ido | 2027-01-01 | Models and experiments | DPO model: joint vs per generator, with a score per generator |
| f5 | done | Ido | 2027-01-02 | Models and experiments | Test transfer across generator models |
| f6 | todo | Ido | 2027-01-02 | Models and experiments | Variations: instruction placement, another source language |
| f7 | done | Ido | 2027-01-04 | Models and experiments | Statistical tests and a detectability score per model |
| f8 | todo | Oren | 2027-01-03 | Models and experiments | Error analysis by task type |
| f9 | todo | Both | 2027-01-04 | Models and experiments | Check the result is not trivial; repeat runs |
| f10 | todo | Oren | 2027-01-05 | Models and experiments | Freeze all results in files |
| f11 | done | Ido | 2026-12-28 | Models and experiments | Compute perplexity per answer and test whether it separates E from H |
| f12 | todo | Ido | 2027-01-03 | Models and experiments | Prompt-aware detector: decide which of the two prompt versions produced the answer |
| f13 | todo | Ido | 2027-01-03 | Models and experiments | Embedding classifier: logistic regression on multilingual-e5-base |
| f14 | done | Ido | 2027-01-02 | Models and experiments | Generate a confirmation set of 600 new prompts |
| f15 | todo | Both | 2027-01-04 | Models and experiments | Proposed: score the frozen detectors once on the confirmation set |
| f16 | done | Ido | 2026-12-31 | Models and experiments | Improvement 1: likelihood ratio with a stronger language model |
| f17 | done | Ido | 2026-12-31 | Models and experiments | Improvement 2: token-level likelihood features instead of the mean only |
| f18 | todo | Ido | 2027-01-02 | Models and experiments | Improvement 3: fine-tune DictaBERT on the prompt and the answer together |
| f19 | todo | Both | 2027-01-03 | Models and experiments | Proposed: translation control, 200 train prompts translated again by another model |
| g1 | todo | Oren | 2027-01-06 | Final presentation | Final figures and tables |
| g2 | todo | Oren | 2027-01-07 | Final presentation | Slides 1-2: definition, achievements, novelty |
| g3 | todo | Ido | 2027-01-08 | Final presentation | Slides 3-4: methodology and results |
| g4 | todo | Oren | 2027-01-08 | Final presentation | Slide 5: conclusions |
| g5 | todo | Both | 2027-01-11 | Final presentation | Bot review and two timed rehearsals |
| g6 | todo | Both | 2027-01-13 | Final presentation | Final presentation |
| h1 | todo | Ido | 2027-01-16 | Repository submission | Organize folders and install files |
| h2 | todo | Oren | 2027-01-18 | Repository submission | README part 1: motivation, task, data |
| h3 | todo | Ido | 2027-01-19 | Repository submission | README part 2: models, results, how to run |
| h4 | todo | Ido | 2027-01-21 | Repository submission | Reproduce everything from a clean environment |
| h5 | todo | Oren | 2027-01-22 | Repository submission | Check numbers match and all decks are there |
| h6 | todo | Both | 2027-01-25 | Repository submission | Final check: secrets, contributions, bot |
| h7 | todo | Both | 2027-01-27 | Repository submission | Submit |

<!-- status-sync: last synced 2026-12-27 -->
