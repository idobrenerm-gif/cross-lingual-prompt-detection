# e8 checks (follow-ups to the 2026-12-14 deck review)

Same c3 split and protocol as d3. Test answers for reporting only (D-041).

## 1. New surface baselines

`length_lr`: logistic regression on answer length in characters. `artifacts_hgb`: HistGradientBoostingClassifier (sklearn defaults) on the 12 `artifacts_lr` features.

| generator | model | train CV AUC [95% CI] | test AUC [95% CI] | test paired accuracy |
|---|---|---|---|---|
| gpt-5-mini | length_lr | 0.502 [0.490, 0.513] | 0.501 [0.476, 0.528] | 0.512 |
| gpt-5-mini | artifacts_hgb | 0.524 [0.502, 0.546] | 0.514 [0.472, 0.557] | 0.523 |
| nemotron | length_lr | 0.581 [0.570, 0.593] | 0.598 [0.573, 0.623] | 0.693 |
| nemotron | artifacts_hgb | 0.555 [0.535, 0.574] | 0.558 [0.517, 0.600] | 0.537 |
| joint | length_lr | 0.541 [0.533, 0.549] | 0.552 [0.533, 0.570] | 0.591 |
| joint | artifacts_hgb | 0.532 [0.517, 0.546] | 0.524 [0.495, 0.554] | 0.524 |

### Earlier models minus the new baselines (test, paired bootstrap over prompts)

| generator | AUC difference | diff [95% CI] | p |
|---|---|---|---|
| gpt-5-mini | artifacts_lr - length_lr | +0.032 [-0.007, +0.071] | 0.114 |
| gpt-5-mini | tfidf_char_lr - length_lr | +0.040 [-0.004, +0.082] | 0.071 |
| gpt-5-mini | tfidf_word_lr - length_lr | +0.009 [-0.034, +0.052] | 0.727 |
| gpt-5-mini | dictabert - length_lr | +0.047 [+0.006, +0.086] | 0.023 |
| gpt-5-mini | artifacts_lr - artifacts_hgb | +0.020 [-0.029, +0.068] | 0.434 |
| gpt-5-mini | tfidf_char_lr - artifacts_hgb | +0.028 [-0.026, +0.083] | 0.323 |
| gpt-5-mini | tfidf_word_lr - artifacts_hgb | -0.003 [-0.060, +0.057] | 0.878 |
| gpt-5-mini | dictabert - artifacts_hgb | +0.034 [-0.019, +0.087] | 0.201 |
| nemotron | artifacts_lr - length_lr | +0.011 [-0.004, +0.026] | 0.140 |
| nemotron | tfidf_char_lr - length_lr | -0.025 [-0.060, +0.007] | 0.130 |
| nemotron | tfidf_word_lr - length_lr | -0.052 [-0.091, -0.015] | 0.006 |
| nemotron | dictabert - length_lr | +0.017 [-0.004, +0.038] | 0.128 |
| nemotron | artifacts_lr - artifacts_hgb | +0.051 [+0.007, +0.096] | 0.020 |
| nemotron | tfidf_char_lr - artifacts_hgb | +0.015 [-0.037, +0.062] | 0.590 |
| nemotron | tfidf_word_lr - artifacts_hgb | -0.012 [-0.065, +0.041] | 0.624 |
| nemotron | dictabert - artifacts_hgb | +0.057 [+0.010, +0.101] | 0.017 |
| joint | artifacts_lr - length_lr | +0.008 [-0.005, +0.021] | 0.216 |
| joint | tfidf_char_lr - length_lr | +0.000 [-0.027, +0.026] | 0.979 |
| joint | tfidf_word_lr - length_lr | -0.037 [-0.068, -0.007] | 0.023 |
| joint | dictabert - length_lr | +0.033 [+0.011, +0.054] | 0.001 |
| joint | artifacts_lr - artifacts_hgb | +0.036 [+0.003, +0.068] | 0.039 |
| joint | tfidf_char_lr - artifacts_hgb | +0.028 [-0.009, +0.065] | 0.124 |
| joint | tfidf_word_lr - artifacts_hgb | -0.009 [-0.048, +0.031] | 0.643 |
| joint | dictabert - artifacts_hgb | +0.060 [+0.025, +0.095] | 0.003 |

### Test AUC by task type

| generator | model | task type | AUC [95% CI] |
|---|---|---|---|
| gpt-5-mini | length_lr | brainstorm | 0.511 [0.462, 0.557] |
| gpt-5-mini | length_lr | open_qa | 0.478 [0.433, 0.521] |
| gpt-5-mini | length_lr | short_writing | 0.516 [0.470, 0.561] |
| gpt-5-mini | artifacts_hgb | brainstorm | 0.538 [0.468, 0.610] |
| gpt-5-mini | artifacts_hgb | open_qa | 0.527 [0.454, 0.606] |
| gpt-5-mini | artifacts_hgb | short_writing | 0.472 [0.393, 0.554] |
| nemotron | length_lr | brainstorm | 0.630 [0.583, 0.678] |
| nemotron | length_lr | open_qa | 0.599 [0.565, 0.636] |
| nemotron | length_lr | short_writing | 0.567 [0.519, 0.617] |
| nemotron | artifacts_hgb | brainstorm | 0.571 [0.495, 0.645] |
| nemotron | artifacts_hgb | open_qa | 0.596 [0.529, 0.661] |
| nemotron | artifacts_hgb | short_writing | 0.512 [0.433, 0.588] |
| joint | length_lr | brainstorm | 0.565 [0.531, 0.600] |
| joint | length_lr | open_qa | 0.562 [0.535, 0.591] |
| joint | length_lr | short_writing | 0.529 [0.496, 0.566] |
| joint | artifacts_hgb | brainstorm | 0.524 [0.469, 0.573] |
| joint | artifacts_hgb | open_qa | 0.550 [0.498, 0.606] |
| joint | artifacts_hgb | short_writing | 0.496 [0.445, 0.548] |

## 2. Length-matched AUC across prompts

AUC over all (E answer, H answer) pairs of one generator, from any two test prompts, whose lengths differ by at most `tolerance` characters (`none` = ordinary AUC). `share_of_pairs` = share of all E x H pairs kept. Per-generator models. CI and differences: bootstrap over prompts, same resamples for every model.

| generator | tolerance | model | share_of_pairs | auc | ci95 | minus_artifacts_lr | diff_ci95_artifacts_lr | p_artifacts_lr | minus_length_lr | diff_ci95_length_lr | p_length_lr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | 5 | artifacts_lr | 0.064 | 0.515 | [0.478, 0.552] |  |  |  | 0.011 | [-0.029, 0.053] | 0.587 |
| gpt-5-mini | 5 | tfidf_char_lr | 0.064 | 0.536 | [0.491, 0.579] | 0.02 | [-0.033, 0.072] | 0.421 | 0.031 | [-0.016, 0.081] | 0.174 |
| gpt-5-mini | 5 | tfidf_word_lr | 0.064 | 0.528 | [0.483, 0.572] | 0.013 | [-0.047, 0.068] | 0.668 | 0.024 | [-0.026, 0.072] | 0.346 |
| gpt-5-mini | 5 | dictabert | 0.064 | 0.541 | [0.499, 0.581] | 0.026 | [-0.026, 0.080] | 0.342 | 0.037 | [-0.006, 0.081] | 0.09 |
| gpt-5-mini | 5 | length_lr | 0.064 | 0.504 | [0.482, 0.524] | -0.011 | [-0.053, 0.029] | 0.587 |  |  |  |
| gpt-5-mini | 5 | artifacts_hgb | 0.064 | 0.51 | [0.459, 0.562] | -0.005 | [-0.071, 0.059] | 0.9 | 0.006 | [-0.050, 0.066] | 0.832 |
| gpt-5-mini | 10 | artifacts_lr | 0.122 | 0.516 | [0.482, 0.548] |  |  |  | 0.01 | [-0.025, 0.047] | 0.559 |
| gpt-5-mini | 10 | tfidf_char_lr | 0.122 | 0.533 | [0.491, 0.572] | 0.017 | [-0.032, 0.065] | 0.476 | 0.027 | [-0.016, 0.071] | 0.191 |
| gpt-5-mini | 10 | tfidf_word_lr | 0.122 | 0.524 | [0.481, 0.565] | 0.009 | [-0.044, 0.060] | 0.771 | 0.019 | [-0.026, 0.064] | 0.423 |
| gpt-5-mini | 10 | dictabert | 0.122 | 0.544 | [0.507, 0.582] | 0.028 | [-0.018, 0.077] | 0.241 | 0.039 | [0.002, 0.076] | 0.038 |
| gpt-5-mini | 10 | length_lr | 0.122 | 0.506 | [0.488, 0.521] | -0.01 | [-0.047, 0.025] | 0.559 |  |  |  |
| gpt-5-mini | 10 | artifacts_hgb | 0.122 | 0.506 | [0.454, 0.556] | -0.01 | [-0.073, 0.050] | 0.753 | 0.0 | [-0.054, 0.055] | 0.999 |
| gpt-5-mini | 20 | artifacts_lr | 0.235 | 0.513 | [0.482, 0.545] |  |  |  | 0.004 | [-0.030, 0.038] | 0.786 |
| gpt-5-mini | 20 | tfidf_char_lr | 0.235 | 0.541 | [0.501, 0.580] | 0.028 | [-0.018, 0.072] | 0.242 | 0.032 | [-0.009, 0.073] | 0.117 |
| gpt-5-mini | 20 | tfidf_word_lr | 0.235 | 0.527 | [0.487, 0.565] | 0.014 | [-0.038, 0.062] | 0.644 | 0.018 | [-0.025, 0.058] | 0.422 |
| gpt-5-mini | 20 | dictabert | 0.235 | 0.548 | [0.513, 0.584] | 0.035 | [-0.008, 0.080] | 0.125 | 0.039 | [0.005, 0.074] | 0.027 |
| gpt-5-mini | 20 | length_lr | 0.235 | 0.509 | [0.494, 0.525] | -0.004 | [-0.038, 0.030] | 0.786 |  |  |  |
| gpt-5-mini | 20 | artifacts_hgb | 0.235 | 0.501 | [0.451, 0.549] | -0.013 | [-0.075, 0.043] | 0.684 | -0.008 | [-0.062, 0.043] | 0.747 |
| gpt-5-mini | none | artifacts_lr | 1.0 | 0.534 | [0.505, 0.562] |  |  |  | 0.032 | [-0.006, 0.072] | 0.103 |
| gpt-5-mini | none | tfidf_char_lr | 1.0 | 0.542 | [0.507, 0.575] | 0.008 | [-0.035, 0.049] | 0.719 | 0.04 | [-0.004, 0.084] | 0.073 |
| gpt-5-mini | none | tfidf_word_lr | 1.0 | 0.51 | [0.475, 0.545] | -0.023 | [-0.068, 0.021] | 0.302 | 0.009 | [-0.035, 0.055] | 0.696 |
| gpt-5-mini | none | dictabert | 1.0 | 0.548 | [0.519, 0.577] | 0.014 | [-0.024, 0.053] | 0.474 | 0.047 | [0.009, 0.086] | 0.02 |
| gpt-5-mini | none | length_lr | 1.0 | 0.501 | [0.475, 0.528] | -0.032 | [-0.072, 0.006] | 0.103 |  |  |  |
| gpt-5-mini | none | artifacts_hgb | 1.0 | 0.514 | [0.469, 0.557] | -0.02 | [-0.074, 0.029] | 0.439 | 0.012 | [-0.037, 0.060] | 0.64 |
| nemotron | 5 | artifacts_lr | 0.05 | 0.554 | [0.517, 0.592] |  |  |  | 0.05 | [0.009, 0.097] | 0.02 |
| nemotron | 5 | tfidf_char_lr | 0.05 | 0.539 | [0.495, 0.584] | -0.015 | [-0.074, 0.044] | 0.64 | 0.035 | [-0.015, 0.086] | 0.162 |
| nemotron | 5 | tfidf_word_lr | 0.05 | 0.533 | [0.489, 0.579] | -0.02 | [-0.077, 0.039] | 0.524 | 0.03 | [-0.019, 0.082] | 0.258 |
| nemotron | 5 | dictabert | 0.05 | 0.567 | [0.523, 0.607] | 0.013 | [-0.035, 0.061] | 0.643 | 0.063 | [0.015, 0.109] | 0.013 |
| nemotron | 5 | length_lr | 0.05 | 0.503 | [0.479, 0.529] | -0.05 | [-0.097, -0.009] | 0.02 |  |  |  |
| nemotron | 5 | artifacts_hgb | 0.05 | 0.508 | [0.458, 0.559] | -0.046 | [-0.103, 0.010] | 0.123 | 0.005 | [-0.053, 0.064] | 0.859 |
| nemotron | 10 | artifacts_lr | 0.096 | 0.558 | [0.522, 0.593] |  |  |  | 0.049 | [0.014, 0.087] | 0.005 |
| nemotron | 10 | tfidf_char_lr | 0.096 | 0.541 | [0.501, 0.582] | -0.017 | [-0.068, 0.038] | 0.541 | 0.033 | [-0.011, 0.078] | 0.137 |
| nemotron | 10 | tfidf_word_lr | 0.096 | 0.52 | [0.478, 0.563] | -0.037 | [-0.092, 0.018] | 0.188 | 0.012 | [-0.036, 0.062] | 0.571 |
| nemotron | 10 | dictabert | 0.096 | 0.566 | [0.527, 0.601] | 0.008 | [-0.036, 0.051] | 0.762 | 0.058 | [0.016, 0.097] | 0.007 |
| nemotron | 10 | length_lr | 0.096 | 0.508 | [0.488, 0.528] | -0.049 | [-0.087, -0.014] | 0.005 |  |  |  |
| nemotron | 10 | artifacts_hgb | 0.096 | 0.511 | [0.462, 0.559] | -0.047 | [-0.102, 0.006] | 0.08 | 0.003 | [-0.051, 0.056] | 0.957 |
| nemotron | 20 | artifacts_lr | 0.186 | 0.558 | [0.526, 0.591] |  |  |  | 0.046 | [0.015, 0.079] | 0.002 |
| nemotron | 20 | tfidf_char_lr | 0.186 | 0.544 | [0.507, 0.581] | -0.013 | [-0.062, 0.036] | 0.572 | 0.033 | [-0.007, 0.070] | 0.099 |
| nemotron | 20 | tfidf_word_lr | 0.186 | 0.52 | [0.481, 0.563] | -0.038 | [-0.088, 0.015] | 0.158 | 0.009 | [-0.034, 0.052] | 0.688 |
| nemotron | 20 | dictabert | 0.186 | 0.569 | [0.536, 0.601] | 0.011 | [-0.029, 0.051] | 0.61 | 0.058 | [0.022, 0.093] | 0.003 |
| nemotron | 20 | length_lr | 0.186 | 0.511 | [0.499, 0.524] | -0.046 | [-0.079, -0.015] | 0.002 |  |  |  |
| nemotron | 20 | artifacts_hgb | 0.186 | 0.51 | [0.464, 0.558] | -0.048 | [-0.102, 0.004] | 0.071 | -0.001 | [-0.050, 0.046] | 0.938 |
| nemotron | none | artifacts_lr | 1.0 | 0.609 | [0.581, 0.636] |  |  |  | 0.011 | [-0.003, 0.026] | 0.111 |
| nemotron | none | tfidf_char_lr | 1.0 | 0.573 | [0.540, 0.606] | -0.036 | [-0.072, -0.000] | 0.046 | -0.025 | [-0.059, 0.009] | 0.163 |
| nemotron | none | tfidf_word_lr | 1.0 | 0.546 | [0.511, 0.583] | -0.063 | [-0.104, -0.024] | 0.003 | -0.052 | [-0.092, -0.014] | 0.01 |
| nemotron | none | dictabert | 1.0 | 0.615 | [0.585, 0.646] | 0.006 | [-0.016, 0.028] | 0.609 | 0.017 | [-0.004, 0.037] | 0.107 |
| nemotron | none | length_lr | 1.0 | 0.598 | [0.574, 0.622] | -0.011 | [-0.026, 0.003] | 0.111 |  |  |  |
| nemotron | none | artifacts_hgb | 1.0 | 0.558 | [0.517, 0.598] | -0.051 | [-0.095, -0.010] | 0.019 | -0.04 | [-0.084, 0.001] | 0.053 |
