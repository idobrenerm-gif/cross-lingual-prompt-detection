# DictaBERT on the c3 split (d4)

Model `dicta-il/dictabert`, label 1 = `en_suffix`, label 0 = `he_prompt`. Trained on all of train, scored once on test. Settings {'epochs': 3, 'lr': 2e-05, 'batch_size': 16, 'max_length': 128, 'seed': 20261202}, device cuda, answers truncated: 0.1%.

| trained on | scored on | test AUC [95% CI] | paired accuracy |
|---|---|---|---|
| gpt-5-mini | gpt-5-mini | 0.548 [0.518, 0.579] | 0.599 |
| nemotron | nemotron | 0.615 [0.585, 0.645] | 0.671 |
| joint | joint | 0.584 [0.560, 0.608] | 0.615 |
| joint | gpt-5-mini | 0.555 [0.522, 0.587] | 0.596 |
| joint | nemotron | 0.610 [0.576, 0.641] | 0.634 |

## BERT minus d3 baselines on test (paired bootstrap over prompts)

| trained on | scored on | baseline | diff [95% CI] | p |
|---|---|---|---|---|
| gpt-5-mini | gpt-5-mini | artifacts_lr | +0.014 [-0.024, +0.053] | 0.478 |
| gpt-5-mini | gpt-5-mini | tfidf_char_lr | +0.006 [-0.032, +0.045] | 0.727 |
| gpt-5-mini | gpt-5-mini | tfidf_word_lr | +0.038 [-0.005, +0.082] | 0.079 |
| nemotron | nemotron | artifacts_lr | +0.006 [-0.017, +0.027] | 0.619 |
| nemotron | nemotron | tfidf_char_lr | +0.042 [+0.009, +0.079] | 0.014 |
| nemotron | nemotron | tfidf_word_lr | +0.069 [+0.029, +0.110] | 0.000 |
| joint | joint | artifacts_lr | +0.024 [+0.004, +0.044] | 0.022 |
| joint | joint | tfidf_char_lr | +0.032 [+0.006, +0.060] | 0.014 |
| joint | joint | tfidf_word_lr | +0.069 [+0.038, +0.100] | 0.000 |
| joint | gpt-5-mini | artifacts_lr | +0.021 [-0.021, +0.063] | 0.309 |
| joint | gpt-5-mini | tfidf_char_lr | +0.013 [-0.027, +0.054] | 0.527 |
| joint | gpt-5-mini | tfidf_word_lr | +0.045 [-0.003, +0.092] | 0.067 |
| joint | nemotron | artifacts_lr | +0.001 [-0.025, +0.025] | 0.975 |
| joint | nemotron | tfidf_char_lr | +0.037 [+0.002, +0.074] | 0.037 |
| joint | nemotron | tfidf_word_lr | +0.064 [+0.023, +0.105] | 0.001 |

## Test AUC by task type

| trained on | scored on | task type | AUC [95% CI] |
|---|---|---|---|
| gpt-5-mini | gpt-5-mini | brainstorm | 0.570 [0.513, 0.629] |
| gpt-5-mini | gpt-5-mini | open_qa | 0.585 [0.542, 0.629] |
| gpt-5-mini | gpt-5-mini | short_writing | 0.491 [0.437, 0.545] |
| nemotron | nemotron | brainstorm | 0.670 [0.609, 0.730] |
| nemotron | nemotron | open_qa | 0.620 [0.573, 0.667] |
| nemotron | nemotron | short_writing | 0.563 [0.511, 0.616] |
| joint | joint | brainstorm | 0.608 [0.564, 0.652] |
| joint | joint | open_qa | 0.605 [0.568, 0.645] |
| joint | joint | short_writing | 0.537 [0.497, 0.579] |
| joint | gpt-5-mini | brainstorm | 0.551 [0.496, 0.607] |
| joint | gpt-5-mini | open_qa | 0.591 [0.537, 0.646] |
| joint | gpt-5-mini | short_writing | 0.518 [0.461, 0.576] |
| joint | nemotron | brainstorm | 0.666 [0.601, 0.730] |
| joint | nemotron | open_qa | 0.616 [0.565, 0.670] |
| joint | nemotron | short_writing | 0.550 [0.494, 0.605] |
