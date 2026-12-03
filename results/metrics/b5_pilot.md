# Pilot analysis (data/raw/generations/b5_pilot)

Label 1 = `en_suffix` (English prompt + "Answer in Hebrew"), label 0 = `he_prompt`. 5-fold cross-validation grouped by prompt id; AUC with a 2000-sample bootstrap 95% CI over prompts; paired accuracy = share of prompts where the English-prompt answer gets the higher score.

## gpt-5-mini

### Data quality

| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|
| he_prompt | 200 | 200 | 2 | 3 | 63 | 8 | 36 | 5 | 155.8 | 160.0 | 0 |
| en_suffix | 200 | 200 | 1 | 2 | 54 | 6 | 32 | 5 | 153.3 | 158.0 | 0 |

### Paired differences (en_suffix minus he_prompt answer, Wilcoxon signed-rank)

| feature | mean he_prompt | mean en_suffix | mean diff | p |
|---|---|---|---|---|
| chars | 155.825 | 153.305 | -2.52 | 0.5 |
| words | 26.125 | 25.7 | -0.425 | 0.62 |
| latin_ratio | 0.0526 | 0.0475 | -0.0051 | 0.44 |
| hebrew_ratio | 0.7012 | 0.7119 | 0.0107 | 0.01 |
| digit_ratio | 0.0117 | 0.0098 | -0.002 | 0.18 |
| emoji | 0.04 | 0.03 | -0.01 | 0.78 |
| line_breaks | 0.85 | 0.725 | -0.125 | 0.6 |
| markdown | 0.025 | 0.025 | 0.0 | 1 |
| numbered_list | 0.065 | 0.03 | -0.035 | 0.35 |
| comma_ratio | 0.0198 | 0.0214 | 0.0016 | 0.056 |
| final_punct | 0.82 | 0.83 | 0.01 | 0.79 |
| over_280 | 0.015 | 0.01 | -0.005 | 0.89 |

### Classifiers (AUC [95% CI] | paired accuracy)

| model | result |
|---|---|
| artifacts_lr | 0.506 [0.474, 0.538] | 0.490 |
| tfidf_char_lr | 0.509 [0.469, 0.550] | 0.547 |
| tfidf_word_lr | 0.504 [0.461, 0.547] | 0.520 |

### By task type (tfidf_char_lr)

| task type | result | prompts |
|---|---|---|
| brainstorm | 0.493 [0.428, 0.563] | 0.582 | 67 |
| open_qa | 0.563 [0.496, 0.634] | 0.627 | 67 |
| short_writing | 0.474 [0.390, 0.548] | 0.432 | 66 |

## nemotron

### Data quality

| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|
| he_prompt | 200 | 200 | 0 | 4 | 39 | 17 | 67 | 16 | 173.7 | 169.0 | 3 |
| en_suffix | 200 | 200 | 0 | 1 | 31 | 15 | 61 | 7 | 150.0 | 146.5 | 4 |

### Paired differences (en_suffix minus he_prompt answer, Wilcoxon signed-rank)

| feature | mean he_prompt | mean en_suffix | mean diff | p |
|---|---|---|---|---|
| chars | 173.72 | 149.965 | -23.755 | 2.9e-14 |
| words | 30.075 | 25.93 | -4.145 | 1.4e-13 |
| latin_ratio | 0.0232 | 0.0227 | -0.0005 | 0.92 |
| hebrew_ratio | 0.7307 | 0.7357 | 0.005 | 0.13 |
| digit_ratio | 0.0133 | 0.0126 | -0.0007 | 0.081 |
| emoji | 0.085 | 0.075 | -0.01 | 0.78 |
| line_breaks | 1.715 | 1.46 | -0.255 | 0.41 |
| markdown | 0.08 | 0.035 | -0.045 | 0.23 |
| numbered_list | 0.11 | 0.115 | 0.005 | 0.89 |
| comma_ratio | 0.0161 | 0.0175 | 0.0015 | 0.33 |
| final_punct | 0.73 | 0.765 | 0.035 | 0.36 |
| over_280 | 0.02 | 0.005 | -0.015 | 0.68 |

### Classifiers (AUC [95% CI] | paired accuracy)

| model | result |
|---|---|
| artifacts_lr | 0.595 [0.565, 0.627] | 0.707 |
| tfidf_char_lr | 0.534 [0.492, 0.574] | 0.542 |
| tfidf_word_lr | 0.529 [0.486, 0.571] | 0.492 |

### By task type (tfidf_char_lr)

| task type | result | prompts |
|---|---|---|
| brainstorm | 0.516 [0.444, 0.590] | 0.493 | 67 |
| open_qa | 0.527 [0.460, 0.596] | 0.560 | 67 |
| short_writing | 0.563 [0.488, 0.642] | 0.576 | 66 |

## Joint model (all generators pooled, grouped CV)

| model | result |
|---|---|
| artifacts_lr | 0.554 [0.533, 0.576] | 0.621 |
| tfidf_char_lr | 0.540 [0.510, 0.571] | 0.555 |
| tfidf_word_lr | 0.507 [0.476, 0.540] | 0.492 |

## Transfer between generators (train -> test)

| model | direction | result |
|---|---|---|
| artifacts_lr | gpt-5-mini->nemotron | 0.541 [0.509, 0.573] | 0.547 |
| artifacts_lr | nemotron->gpt-5-mini | 0.519 [0.490, 0.550] | 0.510 |
| tfidf_char_lr | gpt-5-mini->nemotron | 0.534 [0.493, 0.574] | 0.572 |
| tfidf_char_lr | nemotron->gpt-5-mini | 0.555 [0.511, 0.602] | 0.600 |
| tfidf_word_lr | gpt-5-mini->nemotron | 0.495 [0.455, 0.535] | 0.477 |
| tfidf_word_lr | nemotron->gpt-5-mini | 0.501 [0.459, 0.546] | 0.537 |
