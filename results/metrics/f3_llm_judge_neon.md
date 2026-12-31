# LLM judge without training (f3): f3_judge_neon, test split

Model `gemini-4-neon-medium` through the Antigravity CLI; one answer per call. Score 0-100 = how likely the answer came from the English prompt (label 1 = `en_suffix`). AUC with a bootstrap 95% CI over prompts.

| scored on | mode | answers | AUC [95% CI] | paired accuracy | accuracy at 50 | called English | distinct scores | Spearman with length |
|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | zero_shot | 596 | 0.531 [0.496, 0.565] | 0.517 | 0.500 | 0.862 | 42 | +0.310 |
| gpt-5-mini | few_shot | 596 | 0.539 [0.503, 0.574] | 0.567 | 0.513 | 0.846 | 39 | +0.298 |
| nemotron | zero_shot | 596 | 0.524 [0.485, 0.563] | 0.550 | 0.503 | 0.711 | 42 | +0.189 |
| nemotron | few_shot | 596 | 0.519 [0.480, 0.559] | 0.534 | 0.525 | 0.737 | 40 | +0.179 |
| joint | zero_shot | 1192 | 0.525 [0.500, 0.552] | 0.534 | 0.502 | 0.787 | 49 | +0.233 |
| joint | few_shot | 1192 | 0.526 [0.499, 0.553] | 0.550 | 0.519 | 0.791 | 48 | +0.228 |

## Differences on the same answers (paired bootstrap over prompts)

| scored on | comparison | AUC diff [95% CI] | p |
|---|---|---|---|
| gpt-5-mini | few_shot minus zero_shot | +0.008 [-0.014, +0.030] | 0.444 |
| gpt-5-mini | zero_shot minus artifacts_lr | -0.003 [-0.050, +0.043] | 0.893 |
| gpt-5-mini | zero_shot minus tfidf_char_lr | -0.010 [-0.058, +0.037] | 0.664 |
| gpt-5-mini | zero_shot minus length_lr | +0.030 [-0.011, +0.069] | 0.139 |
| gpt-5-mini | zero_shot minus dictabert | -0.017 [-0.066, +0.029] | 0.452 |
| gpt-5-mini | few_shot minus artifacts_lr | +0.005 [-0.042, +0.053] | 0.828 |
| gpt-5-mini | few_shot minus tfidf_char_lr | -0.002 [-0.050, +0.044] | 0.960 |
| gpt-5-mini | few_shot minus length_lr | +0.038 [-0.002, +0.078] | 0.066 |
| gpt-5-mini | few_shot minus dictabert | -0.009 [-0.056, +0.039] | 0.728 |
| nemotron | few_shot minus zero_shot | -0.005 [-0.032, +0.022] | 0.735 |
| nemotron | zero_shot minus artifacts_lr | -0.085 [-0.138, -0.033] | 0.000 |
| nemotron | zero_shot minus tfidf_char_lr | -0.049 [-0.099, +0.006] | 0.072 |
| nemotron | zero_shot minus length_lr | -0.074 [-0.124, -0.025] | 0.002 |
| nemotron | zero_shot minus dictabert | -0.091 [-0.145, -0.039] | 0.000 |
| nemotron | few_shot minus artifacts_lr | -0.090 [-0.143, -0.035] | 0.001 |
| nemotron | few_shot minus tfidf_char_lr | -0.054 [-0.105, +0.002] | 0.056 |
| nemotron | few_shot minus length_lr | -0.079 [-0.129, -0.027] | 0.000 |
| nemotron | few_shot minus dictabert | -0.096 [-0.150, -0.043] | 0.000 |
| joint | few_shot minus zero_shot | +0.001 [-0.015, +0.018] | 0.852 |
| joint | zero_shot minus artifacts_lr | -0.034 [-0.069, +0.003] | 0.065 |
| joint | zero_shot minus tfidf_char_lr | -0.027 [-0.062, +0.011] | 0.145 |
| joint | zero_shot minus length_lr | -0.026 [-0.058, +0.010] | 0.137 |
| joint | zero_shot minus dictabert | -0.059 [-0.094, -0.020] | 0.002 |
| joint | few_shot minus artifacts_lr | -0.034 [-0.070, +0.005] | 0.088 |
| joint | few_shot minus tfidf_char_lr | -0.026 [-0.062, +0.011] | 0.171 |
| joint | few_shot minus length_lr | -0.025 [-0.060, +0.012] | 0.172 |
| joint | few_shot minus dictabert | -0.058 [-0.096, -0.019] | 0.004 |

## By task type

| scored on | mode | task type | AUC [95% CI] |
|---|---|---|---|
| gpt-5-mini | zero_shot | brainstorm | 0.513 [0.459, 0.566] |
| gpt-5-mini | zero_shot | open_qa | 0.490 [0.432, 0.553] |
| gpt-5-mini | zero_shot | short_writing | 0.590 [0.527, 0.655] |
| gpt-5-mini | few_shot | brainstorm | 0.521 [0.468, 0.579] |
| gpt-5-mini | few_shot | open_qa | 0.516 [0.450, 0.583] |
| gpt-5-mini | few_shot | short_writing | 0.578 [0.516, 0.641] |
| nemotron | zero_shot | brainstorm | 0.457 [0.391, 0.523] |
| nemotron | zero_shot | open_qa | 0.581 [0.516, 0.651] |
| nemotron | zero_shot | short_writing | 0.541 [0.473, 0.612] |
| nemotron | few_shot | brainstorm | 0.474 [0.401, 0.540] |
| nemotron | few_shot | open_qa | 0.551 [0.483, 0.624] |
| nemotron | few_shot | short_writing | 0.537 [0.467, 0.604] |
| joint | zero_shot | brainstorm | 0.488 [0.450, 0.526] |
| joint | zero_shot | open_qa | 0.533 [0.493, 0.576] |
| joint | zero_shot | short_writing | 0.562 [0.516, 0.611] |
| joint | few_shot | brainstorm | 0.496 [0.454, 0.539] |
| joint | few_shot | open_qa | 0.532 [0.486, 0.579] |
| joint | few_shot | short_writing | 0.555 [0.508, 0.605] |

## Length-matched AUC (answers of one generator within 10 characters, as in e8)

| generator | model | AUC [95% CI] | minus length_lr [95% CI] | p |
|---|---|---|---|---|
| gpt-5-mini | artifacts_lr | 0.516 [0.482, 0.548] | +0.010 [-0.025, +0.047] | 0.559 |
| gpt-5-mini | dictabert | 0.544 [0.507, 0.582] | +0.039 [+0.002, +0.076] | 0.038 |
| gpt-5-mini | length_lr | 0.506 [0.488, 0.521] |  |  |
| gpt-5-mini | zero_shot | 0.538 [0.498, 0.578] | +0.033 [-0.011, +0.078] | 0.150 |
| gpt-5-mini | few_shot | 0.545 [0.504, 0.587] | +0.039 [-0.004, +0.084] | 0.080 |
| nemotron | artifacts_lr | 0.558 [0.522, 0.593] | +0.049 [+0.014, +0.087] | 0.005 |
| nemotron | dictabert | 0.566 [0.527, 0.601] | +0.058 [+0.016, +0.097] | 0.007 |
| nemotron | length_lr | 0.508 [0.488, 0.528] |  |  |
| nemotron | zero_shot | 0.540 [0.494, 0.585] | +0.032 [-0.020, +0.081] | 0.197 |
| nemotron | few_shot | 0.529 [0.481, 0.573] | +0.021 [-0.031, +0.071] | 0.405 |

## Calls

| mode | calls | mean seconds | input tokens | output tokens | thinking tokens | settings |
|---|---|---|---|---|---|---|
| zero_shot | 1192 | 13.7 | 720 | 1645 | 1629 | `fa360621dfa533e4` |
| few_shot | 1192 | 18.4 | 1272 | 2522 | 2506 | `fe6473c9718ab5ea` |
