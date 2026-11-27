# Roadmap

Generated plan for the project (D-018). Shared board (Hebrew): https://claude.ai/artifact/7SyTp7t47UyKH3HaHdjkUh . Task status is checked off on the board and mirrored here; edit tasks on the board or ask Claude to change this file.
Source of every requirement: the lecturer's guides, https://www.apartsin.com/teaching/guides/index.html#section-about-genai-llm-courses, the course template (lecture 1023) and the lecturer's spec of 2026-11-27.

## Milestones

| Milestone | Date |
|---|---|
| Proposal presentation | 2026-11-11 |
| Interim presentation | 2026-12-09 |
| Research work complete (internal) | 2026-12-31 |
| Final presentation | 2027-01-13 |
| GitHub submission | 2027-01-27 |

## Requirement checklist

| ID | Due by | Requirement | Source | Covered by |
|---|---|---|---|---|
| S1 | final | Test several commercial generator models | Lecturer's spec (2026-11-27) | T08, T14, T40 |
| S2 | interim | Prompts collected from existing datasets covering diverse tasks | Lecturer's spec (2026-11-27) | T06, T12 |
| S3 | interim | Two prompt forms: Hebrew (LLM-translated) and English + answer-in-Hebrew suffix | Lecturer's spec (2026-11-27) | T07, T09, T13, T14 |
| S4 | final | Variations: task types, suffix placement, original+translation, other languages | Lecturer's spec (2026-11-27) | T12, T41, T42 |
| S5 | interim | Short simple answers (tweet), no reasoning | Lecturer's spec (2026-11-27) | T06, T07 |
| S6 | final | Judge: pretrained BERT binary classifier, joint vs per generator | Lecturer's spec (2026-11-27) | T35, T39 |
| S7 | final | Statistical hypothesis testing | Lecturer's spec (2026-11-27) | T43 |
| S8 | final | Detectability score per model + error analysis by task and prompt | Lecturer's spec (2026-11-27) | T44, T45 |
| P1 | interim | Proposal deck updated to the new direction, PPT and PDF in repo | https://chatgpt.com/g/g-6a68acab3d8c8191a88cc9d056c47b28-llm-course-proposal-reviewer | T02 |
| I1 | interim | Project review: what changed since the proposal and why, novelty | https://www.apartsin.com/teaching/guides/midterm-presentation.html | T27, T33 |
| I2 | interim | At least 3 recent, cited papers in a comparison table | https://www.apartsin.com/teaching/guides/midterm-presentation.html | T25, T26 |
| I3 | interim | Dataset created: sizes, labels, splits, generation method | https://www.apartsin.com/teaching/guides/midterm-presentation.html | T15, T16, T17, T28 |
| I4 | interim | EDA performed and interpreted | https://www.apartsin.com/teaching/guides/eda-for-synthetic-datasets.html | T18, T19, T20, T28 |
| I5 | interim | At least one credible baseline, evaluated with tables and graphs | https://www.apartsin.com/teaching/guides/midterm-presentation.html | T21, T22, T28 |
| I6 | interim | Errors grouped by cause, with real examples | https://www.apartsin.com/teaching/guides/midterm-presentation.html | T24 |
| I7 | interim | Trained / fine-tuned model planned or in progress | https://www.apartsin.com/teaching/guides/midterm-presentation.html | T23 |
| I8 | interim | Concrete data, input/output and error examples | https://www.apartsin.com/teaching/guides/midterm-presentation.html | T24, T28, T30 |
| I9 | interim | Completion plan table ending with preparing the final presentation | https://www.apartsin.com/teaching/guides/midterm-presentation.html | T29 |
| I10 | interim | Course bot review rounds and timed rehearsal | https://www.apartsin.com/teaching/guides/in-class-presentation-prep.html | T31, T32 |
| I11 | interim | After presenting: address feedback, upload PPT and PDF | https://www.apartsin.com/teaching/guides/in-class-presentation-prep.html | T34 |
| F1 | final | Refined project definition, clear in the first minutes | https://www.apartsin.com/teaching/guides/final-presentation.html | T50, T55 |
| F2 | final | Achievements separated from future work, each with evidence | https://www.apartsin.com/teaching/guides/final-presentation.html | T50 |
| F3 | final | Reproducible methodology with justified choices, incl. failed experiments | https://www.apartsin.com/teaching/guides/final-presentation.html | T51 |
| F4 | final | At least 3 models incl. a fine-tuned one and zero/few-shot | https://www.apartsin.com/teaching/guides/final-presentation.html | T36, T37, T38, T51 |
| F5 | final | All methods on the same data, split, metrics and conditions | https://www.apartsin.com/teaching/guides/final-presentation.html | T22, T36, T51 |
| F6 | final | Captioned tables/graphs marking best, baseline and run variation | https://www.apartsin.com/teaching/guides/final-presentation.html | T46, T49 |
| F7 | final | Interpretation and error analysis with confusion matrix and failure cases | https://www.apartsin.com/teaching/guides/final-presentation.html | T45, T52 |
| F8 | final | Conclusions supported by results, specific future work | https://www.apartsin.com/teaching/guides/final-presentation.html | T52 |
| F9 | final | Effort shown through implement-evaluate-improve cycles | https://www.apartsin.com/teaching/guides/final-presentation.html | T47, T51 |
| F10 | final | Course bot review rounds and timed rehearsals | https://www.apartsin.com/teaching/guides/in-class-presentation-prep.html | T53, T54 |
| R1 | repo | Meaningful repo name and description | https://www.apartsin.com/teaching/guides/github-submission.html | T04, T64 |
| R2 | repo | Folder structure per the guide | https://www.apartsin.com/teaching/guides/github-submission.html | T05, T56 |
| R3 | repo | README with the 11 required sections | https://www.apartsin.com/teaching/guides/github-submission.html | T17, T57, T58 |
| R4 | repo | At least 4 captioned figures | https://www.apartsin.com/teaching/guides/github-submission.html | T49, T57 |
| R5 | repo | Generation prompts, configs and scripts stored in the repo | https://www.apartsin.com/teaching/guides/github-submission.html | T08 |
| R6 | repo | Exact train/eval commands, reproducible from a clean environment | https://www.apartsin.com/teaching/guides/github-submission.html | T58, T59 |
| R7 | repo | Numbers match across README, slides and result files | https://www.apartsin.com/teaching/guides/github-submission.html | T48, T60 |
| R8 | repo | No secrets; .env.example provided | https://www.apartsin.com/teaching/guides/github-submission.html | T05, T62 |
| R9 | repo | Notebooks run top to bottom; code in modules | https://www.apartsin.com/teaching/guides/github-submission.html | T56, T59 |
| R10 | repo | All three decks in PPT and PDF | https://www.apartsin.com/teaching/guides/github-submission.html | T61 |
| R11 | repo | Team contributions in the README | https://www.apartsin.com/teaching/guides/github-submission.html | T62 |
| R12 | repo | Repo validator bot review, all issues fixed | https://chatgpt.com/g/g-6a68afd516088191af4236a0a55a333a-llm-course-repo-submission-validator | T63 |
| G1 | interim | Problem justified with evidence, not opinion | https://www.apartsin.com/teaching/guides/project-requirements.html | T25 |
| G2 | interim | Novelty positioned against the literature | https://www.apartsin.com/teaching/guides/project-requirements.html | T25, T26 |
| G3 | final | Clear split of reused, adapted and new components | https://www.apartsin.com/teaching/guides/project-assessment-criteria.html | T50 |
| G4 | interim | No leakage: split by prompt, test untouched during development | https://www.apartsin.com/teaching/guides/project-assessment-criteria.html | T16, T19, T21 |
| G5 | final | Hyperparameter tuning and iterative improvement | https://www.apartsin.com/teaching/guides/project-requirements.html | T10, T35 |
| G6 | final | Documented response to instructor feedback | https://www.apartsin.com/teaching/guides/project-requirements.html | T01, T34 |
| G7 | final | Every design decision justified, incl. ablations | https://www.apartsin.com/teaching/guides/project-requirements.html | T11, T40, T47 |
| G8 | interim | Team and repo registered in the course project registry | https://www.apartsin.com/teaching/guides/in-class-presentation-prep.html | T03 |

## Tasks

Status: `todo` / `doing` / `done`.

| ID | Status | Owner | Due | Milestone | Task | Covers |
|---|---|---|---|---|---|---|
| T01 | todo | Oren | 2026-11-29 | interim | Review updated plan; confirm direction and task split | G6 |
| T02 | todo | Ido | 2026-11-29 | interim | Review the updated proposal deck | P1 |
| T03 | todo | Oren | 2026-11-30 | interim | Confirm team and repo are in the course project registry | G8 |
| T04 | todo | Oren | 2026-11-30 | interim | Confirm the repo submission date on Moodle | R1 |
| T05 | todo | Ido | 2026-11-29 | interim | Set up API keys and the code skeleton | R8, R2 |
| T06 | todo | Oren | 2026-11-30 | interim | Pick prompt datasets; filter to short-answer tasks | S2, S5 |
| T07 | todo | Ido | 2026-11-30 | interim | Hand-test prompt wording in chat | S3, S5 |
| T08 | todo | Ido | 2026-12-01 | interim | Write the generation script with full per-sample records | S1, R5 |
| T09 | todo | Oren | 2026-12-01 | interim | Translate 200 prompts to Hebrew; hand-check 30 | S3 |
| T10 | todo | Ido | 2026-12-01 | interim | Run the pilot: 200 prompts x 2 conditions x 2 models | G5 |
| T11 | todo | Both | 2026-12-02 | interim | Decide next steps from the pilot | G7 |
| T12 | todo | Oren | 2026-12-02 | interim | Build the final list of 1,500 prompts tagged by task type | S2, S4 |
| T13 | todo | Oren | 2026-12-03 | interim | Translate all prompts; hand-check 50 | S3 |
| T14 | todo | Ido | 2026-12-04 | interim | Full generation: 3 models x 2 conditions | S1, S3 |
| T15 | todo | Ido | 2026-12-04 | interim | Filter non-Hebrew, refusals and empty outputs | I3 |
| T16 | todo | Ido | 2026-12-05 | interim | Split train/val/test by prompt id | G4, I3 |
| T17 | todo | Oren | 2026-12-05 | interim | Write the data card | I3, R3 |
| T18 | todo | Oren | 2026-12-05 | interim | EDA part 1: sanity and coverage | I4 |
| T19 | todo | Oren | 2026-12-06 | interim | EDA part 2: lengths, Latin characters, preambles | I4, G4 |
| T20 | todo | Oren | 2026-12-06 | interim | EDA part 3: diversity and near-duplicates | I4 |
| T21 | todo | Ido | 2026-12-06 | interim | Artifacts-only baseline | I5, G4 |
| T22 | todo | Ido | 2026-12-06 | interim | TF-IDF + logistic regression baseline per model | I5, F5 |
| T23 | todo | Ido | 2026-12-07 | interim | First fine-tuned DictaBERT run | I7 |
| T24 | todo | Both | 2026-12-07 | interim | Error analysis: 30 errors grouped by cause | I6, I8 |
| T25 | todo | Oren | 2026-12-04 | interim | Find and read at least 3 papers | I2, G1, G2 |
| T26 | todo | Oren | 2026-12-06 | interim | Paper comparison table | I2, G2 |
| T27 | todo | Oren | 2026-12-07 | interim | Slide 1: project review and what changed | I1 |
| T28 | todo | Ido | 2026-12-07 | interim | Slides 3-4: dataset and baseline | I3, I4, I5, I8 |
| T29 | todo | Ido | 2026-12-07 | interim | Slide 5: completion plan table (export from board) | I9 |
| T30 | todo | Oren | 2026-12-08 | interim | Assemble the deck; add a pipeline diagram | I8 |
| T31 | todo | Both | 2026-12-08 | interim | Midterm bot review rounds | I10 |
| T32 | todo | Both | 2026-12-08 | interim | Timed, recorded rehearsal on Zoom | I10 |
| T33 | todo | Both | 2026-12-09 | interim | Interim presentation (Zoom) | I1 |
| T34 | todo | Oren | 2026-12-11 | interim | Address feedback; upload PPT and PDF | I11, G6 |
| T35 | todo | Ido | 2026-12-15 | research | Full DictaBERT fine-tuning with hyperparameter search | S6, G5 |
| T36 | todo | Ido | 2026-12-16 | research | AlephBERT as a second fine-tuned model | F4, F5 |
| T37 | todo | Ido | 2026-12-20 | research | LoRA fine-tuning of a small LLM | F4 |
| T38 | todo | Oren | 2026-12-18 | research | Zero-shot and few-shot LLM judges | F4 |
| T39 | todo | Ido | 2026-12-20 | research | Joint vs per-generator classifier | S6 |
| T40 | todo | Ido | 2026-12-22 | research | Cross-generator matrix | S1, G7 |
| T41 | todo | Oren | 2026-12-22 | research | Variations: suffix placement, original+translation | S4 |
| T42 | todo | Oren | 2026-12-24 | research | An additional source language beyond English | S4 |
| T43 | todo | Ido | 2026-12-27 | research | Statistical tests: McNemar, CIs, multiple-comparison correction | S7 |
| T44 | todo | Ido | 2026-12-28 | research | Detectability score per generator | S8 |
| T45 | todo | Oren | 2026-12-29 | research | Error analysis by task type and prompt; confusion matrices | S8, F7 |
| T46 | todo | Ido | 2026-12-29 | research | Repeated runs with different seeds | F6 |
| T47 | todo | Both | 2026-12-30 | research | Ablation: remove preambles, normalize length | G7, F9 |
| T48 | todo | Both | 2026-12-31 | research | Freeze results as CSV files | R7 |
| T49 | todo | Oren | 2027-01-03 | final | Final captioned tables and figures | F6, R4 |
| T50 | todo | Oren | 2027-01-05 | final | Slides 1-2: definition, achievements, novelty | F1, F2, G3 |
| T51 | todo | Ido | 2027-01-06 | final | Slides 3-4: methodology and results | F3, F4, F5, F9 |
| T52 | todo | Both | 2027-01-07 | final | Slide 5: interpretation and conclusions | F7, F8 |
| T53 | todo | Both | 2027-01-09 | final | Final bot review rounds | F10 |
| T54 | todo | Both | 2027-01-11 | final | Two timed rehearsals | F10 |
| T55 | todo | Both | 2027-01-13 | final | Final presentation | F1 |
| T56 | todo | Ido | 2027-01-16 | repo | Organize folders and environment files | R2, R9 |
| T57 | todo | Oren | 2027-01-18 | repo | README part 1 | R3, R4 |
| T58 | todo | Ido | 2027-01-19 | repo | README part 2 | R3, R6 |
| T59 | todo | Ido | 2027-01-21 | repo | Reproduce from a clean environment | R6, R9 |
| T60 | todo | Oren | 2027-01-22 | repo | Check numbers match across README, slides and results | R7 |
| T61 | todo | Oren | 2027-01-22 | repo | All three decks in PPT and PDF | R10 |
| T62 | todo | Both | 2027-01-23 | repo | Secret scan and team contributions | R8, R11 |
| T63 | todo | Both | 2027-01-25 | repo | Repo validator bot and fixes | R12 |
| T64 | todo | Both | 2027-01-27 | repo | Submit | R1 |

<!-- status-sync: last synced never -->
