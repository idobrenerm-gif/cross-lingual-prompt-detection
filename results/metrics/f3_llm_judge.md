# LLM judge without training (f3): f3_judge, test split

Model `gemini-helium-medium` through the Antigravity CLI; one answer per call. Score 0-100 = how likely the answer came from the English prompt (label 1 = `en_suffix`). AUC with a bootstrap 95% CI over prompts.

| scored on | mode | answers | AUC [95% CI] | paired accuracy | accuracy at 50 | called English | distinct scores | Spearman with length |
|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | zero_shot | 596 | 0.517 [0.483, 0.551] | 0.503 | 0.492 | 0.904 | 38 | +0.308 |
| gpt-5-mini | few_shot | 596 | 0.529 [0.492, 0.567] | 0.542 | 0.508 | 0.867 | 37 | +0.310 |
| nemotron | zero_shot | 596 | 0.508 [0.472, 0.545] | 0.518 | 0.497 | 0.812 | 36 | +0.223 |
| nemotron | few_shot | 596 | 0.500 [0.460, 0.540] | 0.493 | 0.492 | 0.787 | 36 | +0.184 |
| joint | zero_shot | 1192 | 0.510 [0.486, 0.534] | 0.511 | 0.494 | 0.858 | 43 | +0.250 |
| joint | few_shot | 1192 | 0.516 [0.488, 0.542] | 0.518 | 0.500 | 0.827 | 40 | +0.237 |

## Differences on the same answers (paired bootstrap over prompts)

| scored on | comparison | AUC diff [95% CI] | p |
|---|---|---|---|
| gpt-5-mini | few_shot minus zero_shot | +0.012 [-0.020, +0.044] | 0.465 |
| gpt-5-mini | zero_shot minus artifacts_lr | -0.017 [-0.064, +0.028] | 0.483 |
| gpt-5-mini | zero_shot minus tfidf_char_lr | -0.024 [-0.070, +0.021] | 0.302 |
| gpt-5-mini | zero_shot minus length_lr | +0.016 [-0.023, +0.053] | 0.434 |
| gpt-5-mini | zero_shot minus dictabert | -0.031 [-0.078, +0.016] | 0.190 |
| gpt-5-mini | few_shot minus artifacts_lr | -0.005 [-0.053, +0.046] | 0.873 |
| gpt-5-mini | few_shot minus tfidf_char_lr | -0.012 [-0.062, +0.037] | 0.653 |
| gpt-5-mini | few_shot minus length_lr | +0.028 [-0.014, +0.068] | 0.174 |
| gpt-5-mini | few_shot minus dictabert | -0.019 [-0.068, +0.032] | 0.460 |
| nemotron | few_shot minus zero_shot | -0.008 [-0.042, +0.023] | 0.631 |
| nemotron | zero_shot minus artifacts_lr | -0.101 [-0.151, -0.050] | 0.000 |
| nemotron | zero_shot minus tfidf_char_lr | -0.065 [-0.113, -0.013] | 0.017 |
| nemotron | zero_shot minus length_lr | -0.090 [-0.135, -0.043] | 0.000 |
| nemotron | zero_shot minus dictabert | -0.107 [-0.160, -0.054] | 0.000 |
| nemotron | few_shot minus artifacts_lr | -0.109 [-0.161, -0.056] | 0.000 |
| nemotron | few_shot minus tfidf_char_lr | -0.073 [-0.125, -0.020] | 0.008 |
| nemotron | few_shot minus length_lr | -0.098 [-0.147, -0.047] | 0.000 |
| nemotron | few_shot minus dictabert | -0.115 [-0.168, -0.062] | 0.000 |
| joint | few_shot minus zero_shot | +0.005 [-0.017, +0.027] | 0.644 |
| joint | zero_shot minus artifacts_lr | -0.049 [-0.082, -0.014] | 0.007 |
| joint | zero_shot minus tfidf_char_lr | -0.042 [-0.075, -0.008] | 0.019 |
| joint | zero_shot minus length_lr | -0.041 [-0.072, -0.007] | 0.023 |
| joint | zero_shot minus dictabert | -0.074 [-0.109, -0.039] | 0.001 |
| joint | few_shot minus artifacts_lr | -0.044 [-0.080, -0.007] | 0.021 |
| joint | few_shot minus tfidf_char_lr | -0.036 [-0.074, +0.001] | 0.052 |
| joint | few_shot minus length_lr | -0.036 [-0.071, -0.001] | 0.046 |
| joint | few_shot minus dictabert | -0.068 [-0.106, -0.029] | 0.000 |

## By task type

| scored on | mode | task type | AUC [95% CI] |
|---|---|---|---|
| gpt-5-mini | zero_shot | brainstorm | 0.498 [0.445, 0.552] |
| gpt-5-mini | zero_shot | open_qa | 0.486 [0.422, 0.551] |
| gpt-5-mini | zero_shot | short_writing | 0.577 [0.514, 0.642] |
| gpt-5-mini | few_shot | brainstorm | 0.515 [0.453, 0.579] |
| gpt-5-mini | few_shot | open_qa | 0.524 [0.456, 0.589] |
| gpt-5-mini | few_shot | short_writing | 0.552 [0.483, 0.623] |
| nemotron | zero_shot | brainstorm | 0.451 [0.385, 0.516] |
| nemotron | zero_shot | open_qa | 0.546 [0.481, 0.613] |
| nemotron | zero_shot | short_writing | 0.534 [0.464, 0.602] |
| nemotron | few_shot | brainstorm | 0.477 [0.404, 0.549] |
| nemotron | few_shot | open_qa | 0.504 [0.437, 0.571] |
| nemotron | few_shot | short_writing | 0.518 [0.453, 0.589] |
| joint | zero_shot | brainstorm | 0.473 [0.437, 0.510] |
| joint | zero_shot | open_qa | 0.516 [0.477, 0.556] |
| joint | zero_shot | short_writing | 0.551 [0.502, 0.598] |
| joint | few_shot | brainstorm | 0.496 [0.451, 0.540] |
| joint | few_shot | open_qa | 0.516 [0.471, 0.564] |
| joint | few_shot | short_writing | 0.537 [0.484, 0.591] |

## Length-matched AUC (answers of one generator within 10 characters, as in e8)

| generator | model | AUC [95% CI] | minus length_lr [95% CI] | p |
|---|---|---|---|---|
| gpt-5-mini | artifacts_lr | 0.516 [0.482, 0.548] | +0.010 [-0.025, +0.047] | 0.559 |
| gpt-5-mini | dictabert | 0.544 [0.507, 0.582] | +0.039 [+0.002, +0.076] | 0.038 |
| gpt-5-mini | length_lr | 0.506 [0.488, 0.521] |  |  |
| gpt-5-mini | zero_shot | 0.517 [0.475, 0.560] | +0.012 [-0.032, +0.058] | 0.610 |
| gpt-5-mini | few_shot | 0.539 [0.495, 0.583] | +0.034 [-0.011, +0.083] | 0.150 |
| nemotron | artifacts_lr | 0.558 [0.522, 0.593] | +0.049 [+0.014, +0.087] | 0.005 |
| nemotron | dictabert | 0.566 [0.527, 0.601] | +0.058 [+0.016, +0.097] | 0.007 |
| nemotron | length_lr | 0.508 [0.488, 0.528] |  |  |
| nemotron | zero_shot | 0.531 [0.489, 0.576] | +0.023 [-0.022, +0.073] | 0.342 |
| nemotron | few_shot | 0.516 [0.469, 0.561] | +0.008 [-0.048, +0.060] | 0.754 |

## Calls

| mode | calls | mean seconds | input tokens | output tokens | thinking tokens | settings |
|---|---|---|---|---|---|---|
| zero_shot | 1192 | 4.4 | 720 | 912 | 896 | `bc6d4257e08b7992` |
| few_shot | 1192 | 5.9 | 1272 | 1486 | 1470 | `2a2c729b8cbc5e4d` |
