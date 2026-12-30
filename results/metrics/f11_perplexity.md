# Perplexity (f11)

Model `Qwen/Qwen2.5-0.5B`, not trained. E = `en_suffix`, H = `he_prompt`. The direction of the score is chosen on train; test is for reporting only (D-041).

| generator | split | median E | median H | log-ppl E - H [95% CI] | E higher | Wilcoxon p | Spearman with length |
|---|---|---|---|---|---|---|---|
| gpt-5-mini | train | 99.47 | 101.77 | -0.021 [-0.053, +0.013] | 48.5% | 0.12 | -0.065 |
| gpt-5-mini | test | 106.79 | 108.10 | -0.068 [-0.129, -0.008] | 44.6% | 0.0068 | +0.024 |
| nemotron | train | 89.11 | 85.52 | +0.039 [+0.003, +0.078] | 51.3% | 0.072 | -0.093 |
| nemotron | test | 94.05 | 86.84 | +0.106 [+0.034, +0.180] | 55.7% | 0.011 | -0.078 |
| joint | train | 94.02 | 93.71 | +0.009 [-0.016, +0.036] | 49.7% | 0.67 | -0.085 |
| joint | test | 98.25 | 97.57 | +0.019 [-0.032, +0.067] | 45.6% | 0.94 | -0.031 |

## AUC

| generator | direction (train) | train AUC [95% CI] | test AUC [95% CI] | test paired accuracy |
|---|---|---|---|---|
| gpt-5-mini | E lower | 0.508 [0.495, 0.520] | 0.522 [0.498, 0.547] | 0.554 |
| nemotron | E higher | 0.516 [0.502, 0.530] | 0.533 [0.505, 0.561] | 0.560 |
| joint | E higher | 0.504 [0.494, 0.514] | 0.506 [0.486, 0.525] | 0.503 |

## Perplexity minus earlier models (test, paired bootstrap over prompts)

| generator | model | diff [95% CI] | p |
|---|---|---|---|
| gpt-5-mini | artifacts_lr | -0.012 [-0.048, +0.024] | 0.538 |
| gpt-5-mini | tfidf_char_lr | -0.020 [-0.060, +0.022] | 0.363 |
| gpt-5-mini | tfidf_word_lr | +0.012 [-0.031, +0.054] | 0.569 |
| gpt-5-mini | dictabert | -0.026 [-0.067, +0.014] | 0.202 |
| gpt-5-mini | length_lr | +0.021 [-0.010, +0.051] | 0.204 |
| nemotron | artifacts_lr | -0.076 [-0.112, -0.043] | 0.000 |
| nemotron | tfidf_char_lr | -0.040 [-0.080, +0.000] | 0.051 |
| nemotron | tfidf_word_lr | -0.013 [-0.058, +0.031] | 0.562 |
| nemotron | dictabert | -0.082 [-0.115, -0.049] | 0.000 |
| nemotron | length_lr | -0.065 [-0.099, -0.034] | 0.000 |
| joint | artifacts_lr | -0.054 [-0.077, -0.031] | 0.000 |
| joint | tfidf_char_lr | -0.046 [-0.075, -0.019] | 0.002 |
| joint | tfidf_word_lr | -0.009 [-0.041, +0.022] | 0.619 |
| joint | dictabert | -0.078 [-0.104, -0.053] | 0.000 |
| joint | length_lr | -0.046 [-0.067, -0.023] | 0.000 |

## Test AUC by task type

| generator | task type | AUC [95% CI] |
|---|---|---|
| gpt-5-mini | brainstorm | 0.505 [0.465, 0.542] |
| gpt-5-mini | open_qa | 0.509 [0.469, 0.549] |
| gpt-5-mini | short_writing | 0.568 [0.511, 0.623] |
| nemotron | brainstorm | 0.562 [0.504, 0.618] |
| nemotron | open_qa | 0.533 [0.486, 0.582] |
| nemotron | short_writing | 0.501 [0.442, 0.562] |
| joint | brainstorm | 0.530 [0.498, 0.561] |
| joint | open_qa | 0.513 [0.479, 0.547] |
| joint | short_writing | 0.469 [0.429, 0.509] |

## Length-matched AUC (test)

Only (E, H) pairs whose lengths differ by at most `tolerance` characters; method in `e8_checks.md`.

| generator | tolerance | model | share_of_pairs | auc | ci95 | minus_artifacts_lr | diff_ci95_artifacts_lr | p_artifacts_lr | minus_length_lr | diff_ci95_length_lr | p_length_lr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | 5 | dictabert | 0.064 | 0.541 | [0.499, 0.581] | 0.026 | [-0.026, 0.080] | 0.342 | 0.037 | [-0.006, 0.081] | 0.09 |
| gpt-5-mini | 5 | perplexity | 0.064 | 0.536 | [0.497, 0.572] | 0.021 | [-0.027, 0.070] | 0.4 | 0.032 | [-0.010, 0.075] | 0.123 |
| gpt-5-mini | 5 | length_lr | 0.064 | 0.504 | [0.482, 0.524] | -0.011 | [-0.053, 0.029] | 0.587 |  |  |  |
| gpt-5-mini | 10 | dictabert | 0.122 | 0.544 | [0.507, 0.582] | 0.028 | [-0.018, 0.077] | 0.241 | 0.039 | [0.002, 0.076] | 0.038 |
| gpt-5-mini | 10 | perplexity | 0.122 | 0.532 | [0.498, 0.567] | 0.017 | [-0.029, 0.063] | 0.461 | 0.027 | [-0.011, 0.064] | 0.141 |
| gpt-5-mini | 10 | length_lr | 0.122 | 0.506 | [0.488, 0.521] | -0.01 | [-0.047, 0.025] | 0.559 |  |  |  |
| gpt-5-mini | 20 | dictabert | 0.235 | 0.548 | [0.513, 0.584] | 0.035 | [-0.008, 0.080] | 0.125 | 0.039 | [0.005, 0.074] | 0.027 |
| gpt-5-mini | 20 | perplexity | 0.235 | 0.53 | [0.498, 0.562] | 0.017 | [-0.025, 0.058] | 0.457 | 0.021 | [-0.014, 0.054] | 0.208 |
| gpt-5-mini | 20 | length_lr | 0.235 | 0.509 | [0.494, 0.525] | -0.004 | [-0.038, 0.030] | 0.786 |  |  |  |
| gpt-5-mini | none | dictabert | 1.0 | 0.548 | [0.519, 0.577] | 0.014 | [-0.024, 0.053] | 0.474 | 0.047 | [0.009, 0.086] | 0.02 |
| gpt-5-mini | none | perplexity | 1.0 | 0.522 | [0.498, 0.546] | -0.012 | [-0.046, 0.023] | 0.538 | 0.021 | [-0.010, 0.051] | 0.189 |
| gpt-5-mini | none | length_lr | 1.0 | 0.501 | [0.475, 0.528] | -0.032 | [-0.072, 0.006] | 0.103 |  |  |  |
| nemotron | 5 | dictabert | 0.05 | 0.567 | [0.523, 0.607] | 0.013 | [-0.035, 0.061] | 0.643 | 0.063 | [0.015, 0.109] | 0.013 |
| nemotron | 5 | perplexity | 0.05 | 0.524 | [0.487, 0.564] | -0.029 | [-0.080, 0.021] | 0.245 | 0.021 | [-0.023, 0.066] | 0.366 |
| nemotron | 5 | length_lr | 0.05 | 0.503 | [0.479, 0.529] | -0.05 | [-0.097, -0.009] | 0.02 |  |  |  |
| nemotron | 10 | dictabert | 0.096 | 0.566 | [0.527, 0.601] | 0.008 | [-0.036, 0.051] | 0.762 | 0.058 | [0.016, 0.097] | 0.007 |
| nemotron | 10 | perplexity | 0.096 | 0.528 | [0.494, 0.562] | -0.029 | [-0.073, 0.017] | 0.225 | 0.02 | [-0.019, 0.058] | 0.324 |
| nemotron | 10 | length_lr | 0.096 | 0.508 | [0.488, 0.528] | -0.049 | [-0.087, -0.014] | 0.005 |  |  |  |
| nemotron | 20 | dictabert | 0.186 | 0.569 | [0.536, 0.601] | 0.011 | [-0.029, 0.051] | 0.61 | 0.058 | [0.022, 0.093] | 0.003 |
| nemotron | 20 | perplexity | 0.186 | 0.531 | [0.499, 0.563] | -0.027 | [-0.068, 0.016] | 0.234 | 0.02 | [-0.016, 0.052] | 0.289 |
| nemotron | 20 | length_lr | 0.186 | 0.511 | [0.499, 0.524] | -0.046 | [-0.079, -0.015] | 0.002 |  |  |  |
| nemotron | none | dictabert | 1.0 | 0.615 | [0.585, 0.646] | 0.006 | [-0.016, 0.028] | 0.609 | 0.017 | [-0.004, 0.037] | 0.107 |
| nemotron | none | perplexity | 1.0 | 0.533 | [0.502, 0.561] | -0.076 | [-0.110, -0.042] | 0.0 | -0.065 | [-0.100, -0.033] | 0.0 |
| nemotron | none | length_lr | 1.0 | 0.598 | [0.574, 0.622] | -0.011 | [-0.026, 0.003] | 0.111 |  |  |  |
