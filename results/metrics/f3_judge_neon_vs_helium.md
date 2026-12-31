# Second judge model (f3): f3_judge_neon against f3_judge, test split

Paired bootstrap over prompts. Holm: over the 4 tests against chance (2 generators, 2 modes).

| scored on | mode | AUC f3_judge_neon | AUC f3_judge | difference [95% CI] | p | f3_judge_neon above chance, p | Holm p |
|---|---|---|---|---|---|---|---|
| gpt-5-mini | zero_shot | 0.531 | 0.517 | +0.014 [-0.015, +0.042] | 0.350 | 0.084 | 0.252 |
| gpt-5-mini | few_shot | 0.539 | 0.529 | +0.010 [-0.020, +0.042] | 0.489 | 0.030 | 0.120 |
| nemotron | zero_shot | 0.524 | 0.508 | +0.016 [-0.014, +0.046] | 0.289 | 0.230 | 0.460 |
| nemotron | few_shot | 0.519 | 0.500 | +0.019 [-0.013, +0.051] | 0.249 | 0.338 | 0.460 |
| joint | zero_shot | 0.525 | 0.510 | +0.015 [-0.005, +0.033] | 0.146 | 0.045 |  |
| joint | few_shot | 0.526 | 0.516 | +0.011 [-0.011, +0.033] | 0.324 | 0.058 |  |
