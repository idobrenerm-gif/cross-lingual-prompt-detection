# Baselines on the c3 split (d3)

Label 1 = `en_suffix`, label 0 = `he_prompt`. Train CV uses the fixed c3 folds (by prompt id); test = model trained on all of train, scored once on the held-out test set.

| generator | model | train CV AUC [95% CI] | test AUC [95% CI] | test paired accuracy |
|---|---|---|---|---|
| gpt-5-mini | artifacts_lr | 0.520 [0.505, 0.534] | 0.534 [0.505, 0.563] | 0.547 |
| gpt-5-mini | tfidf_char_lr | 0.531 [0.513, 0.548] | 0.542 [0.509, 0.574] | 0.572 |
| gpt-5-mini | tfidf_word_lr | 0.513 [0.495, 0.531] | 0.510 [0.475, 0.545] | 0.530 |
| nemotron | artifacts_lr | 0.587 [0.573, 0.600] | 0.609 [0.581, 0.636] | 0.664 |
| nemotron | tfidf_char_lr | 0.564 [0.547, 0.581] | 0.573 [0.538, 0.605] | 0.604 |
| nemotron | tfidf_word_lr | 0.529 [0.512, 0.547] | 0.546 [0.508, 0.581] | 0.565 |
| joint | artifacts_lr | 0.546 [0.537, 0.556] | 0.560 [0.539, 0.580] | 0.581 |
| joint | tfidf_char_lr | 0.536 [0.524, 0.547] | 0.552 [0.529, 0.575] | 0.565 |
| joint | tfidf_word_lr | 0.512 [0.499, 0.525] | 0.515 [0.487, 0.542] | 0.524 |

## Model comparisons on test (paired bootstrap over prompts)

| generator | AUC difference | diff [95% CI] | p |
|---|---|---|---|
| gpt-5-mini | artifacts_lr - tfidf_char_lr | -0.008 [-0.048, +0.034] | 0.720 |
| gpt-5-mini | artifacts_lr - tfidf_word_lr | +0.023 [-0.023, +0.070] | 0.292 |
| gpt-5-mini | tfidf_char_lr - tfidf_word_lr | +0.031 [-0.005, +0.067] | 0.086 |
| nemotron | artifacts_lr - tfidf_char_lr | +0.036 [+0.003, +0.075] | 0.039 |
| nemotron | artifacts_lr - tfidf_word_lr | +0.063 [+0.023, +0.104] | 0.001 |
| nemotron | tfidf_char_lr - tfidf_word_lr | +0.027 [-0.011, +0.063] | 0.155 |
| joint | artifacts_lr - tfidf_char_lr | +0.008 [-0.018, +0.035] | 0.547 |
| joint | artifacts_lr - tfidf_word_lr | +0.045 [+0.013, +0.077] | 0.003 |
| joint | tfidf_char_lr - tfidf_word_lr | +0.037 [+0.011, +0.063] | 0.002 |

## Test AUC by task type

| generator | model | task type | AUC [95% CI] |
|---|---|---|---|
| gpt-5-mini | artifacts_lr | brainstorm | 0.546 [0.495, 0.602] |
| gpt-5-mini | artifacts_lr | open_qa | 0.559 [0.516, 0.608] |
| gpt-5-mini | artifacts_lr | short_writing | 0.504 [0.451, 0.554] |
| gpt-5-mini | tfidf_char_lr | brainstorm | 0.590 [0.537, 0.646] |
| gpt-5-mini | tfidf_char_lr | open_qa | 0.550 [0.503, 0.605] |
| gpt-5-mini | tfidf_char_lr | short_writing | 0.490 [0.430, 0.553] |
| gpt-5-mini | tfidf_word_lr | brainstorm | 0.552 [0.491, 0.615] |
| gpt-5-mini | tfidf_word_lr | open_qa | 0.522 [0.466, 0.576] |
| gpt-5-mini | tfidf_word_lr | short_writing | 0.465 [0.398, 0.535] |
| nemotron | artifacts_lr | brainstorm | 0.654 [0.603, 0.707] |
| nemotron | artifacts_lr | open_qa | 0.619 [0.580, 0.663] |
| nemotron | artifacts_lr | short_writing | 0.556 [0.502, 0.611] |
| nemotron | tfidf_char_lr | brainstorm | 0.566 [0.512, 0.619] |
| nemotron | tfidf_char_lr | open_qa | 0.639 [0.590, 0.692] |
| nemotron | tfidf_char_lr | short_writing | 0.505 [0.441, 0.569] |
| nemotron | tfidf_word_lr | brainstorm | 0.516 [0.454, 0.575] |
| nemotron | tfidf_word_lr | open_qa | 0.626 [0.567, 0.684] |
| nemotron | tfidf_word_lr | short_writing | 0.491 [0.428, 0.561] |
| joint | artifacts_lr | brainstorm | 0.587 [0.550, 0.626] |
| joint | artifacts_lr | open_qa | 0.580 [0.552, 0.611] |
| joint | artifacts_lr | short_writing | 0.518 [0.483, 0.552] |
| joint | tfidf_char_lr | brainstorm | 0.567 [0.528, 0.606] |
| joint | tfidf_char_lr | open_qa | 0.593 [0.558, 0.630] |
| joint | tfidf_char_lr | short_writing | 0.493 [0.452, 0.535] |
| joint | tfidf_word_lr | brainstorm | 0.513 [0.460, 0.562] |
| joint | tfidf_word_lr | open_qa | 0.549 [0.514, 0.584] |
| joint | tfidf_word_lr | short_writing | 0.485 [0.437, 0.532] |
