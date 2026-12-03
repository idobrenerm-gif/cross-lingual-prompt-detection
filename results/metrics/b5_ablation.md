# Pilot analysis (data/raw/generations/b5_pilot + data/raw/generations/b5_ablation)

Label 1 = `en_suffix` (English prompt + "Answer in Hebrew"), label 0 = `he_prompt_no_lang`. 5-fold cross-validation grouped by prompt id; AUC with a 2000-sample bootstrap 95% CI over prompts; paired accuracy = share of prompts where the English-prompt answer gets the higher score.

## gpt-5-mini

### Data quality

| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|
| he_prompt_no_lang | 200 | 200 | 2 | 1 | 64 | 8 | 34 | 5 | 155.3 | 154.5 | 0 |
| en_suffix | 200 | 200 | 1 | 2 | 54 | 6 | 32 | 5 | 153.3 | 158.0 | 0 |

### Paired differences (en_suffix minus he_prompt_no_lang answer, Wilcoxon signed-rank)

| feature | mean he_prompt_no_lang | mean en_suffix | mean diff | p |
|---|---|---|---|---|
| chars | 155.32 | 153.305 | -2.015 | 0.88 |
| words | 26.03 | 25.7 | -0.33 | 0.97 |
| latin_ratio | 0.0572 | 0.0475 | -0.0098 | 0.3 |
| hebrew_ratio | 0.6981 | 0.7119 | 0.0138 | 0.012 |
| digit_ratio | 0.011 | 0.0098 | -0.0013 | 0.28 |
| emoji | 0.04 | 0.03 | -0.01 | 0.78 |
| line_breaks | 0.77 | 0.725 | -0.045 | 0.99 |
| markdown | 0.025 | 0.025 | 0.0 | 1 |
| numbered_list | 0.055 | 0.03 | -0.025 | 0.5 |
| comma_ratio | 0.0208 | 0.0214 | 0.0007 | 0.43 |
| final_punct | 0.84 | 0.83 | -0.01 | 0.8 |
| over_280 | 0.005 | 0.01 | 0.005 | 0.89 |

### Classifiers (AUC [95% CI] | paired accuracy)

| model | result |
|---|---|
| artifacts_lr | 0.514 [0.481, 0.549] | 0.507 |
| tfidf_char_lr | 0.489 [0.448, 0.530] | 0.445 |
| tfidf_word_lr | 0.500 [0.451, 0.548] | 0.490 |

### By task type (tfidf_word_lr)

| task type | result | prompts |
|---|---|---|
| brainstorm | 0.500 [0.430, 0.569] | 0.522 | 67 |
| open_qa | 0.467 [0.394, 0.539] | 0.470 | 67 |
| short_writing | 0.520 [0.429, 0.611] | 0.477 | 66 |

## nemotron

### Data quality

| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|
| he_prompt_no_lang | 200 | 200 | 46 | 7 | 76 | 20 | 66 | 17 | 175.7 | 174.5 | 5 |
| en_suffix | 200 | 200 | 0 | 1 | 31 | 15 | 61 | 7 | 150.0 | 146.5 | 4 |

### Paired differences (en_suffix minus he_prompt_no_lang answer, Wilcoxon signed-rank)

| feature | mean he_prompt_no_lang | mean en_suffix | mean diff | p |
|---|---|---|---|---|
| chars | 175.725 | 149.965 | -25.76 | 2.8e-13 |
| words | 29.59 | 25.93 | -3.66 | 4.8e-09 |
| latin_ratio | 0.1924 | 0.0227 | -0.1697 | 2.3e-07 |
| hebrew_ratio | 0.5566 | 0.7357 | 0.1791 | 1.4e-13 |
| digit_ratio | 0.0137 | 0.0126 | -0.001 | 0.6 |
| emoji | 0.1 | 0.075 | -0.025 | 0.5 |
| line_breaks | 1.815 | 1.46 | -0.355 | 0.59 |
| markdown | 0.085 | 0.035 | -0.05 | 0.18 |
| numbered_list | 0.12 | 0.115 | -0.005 | 0.9 |
| comma_ratio | 0.0191 | 0.0175 | -0.0015 | 0.12 |
| final_punct | 0.75 | 0.765 | 0.015 | 0.71 |
| over_280 | 0.035 | 0.005 | -0.03 | 0.41 |

### Classifiers (AUC [95% CI] | paired accuracy)

| model | result |
|---|---|
| artifacts_lr | 0.666 [0.630, 0.703] | 0.732 |
| tfidf_char_lr | 0.593 [0.549, 0.635] | 0.570 |
| tfidf_word_lr | 0.566 [0.522, 0.612] | 0.557 |

### By task type (tfidf_char_lr)

| task type | result | prompts |
|---|---|---|
| brainstorm | 0.645 [0.576, 0.715] | 0.642 | 67 |
| open_qa | 0.573 [0.492, 0.650] | 0.537 | 67 |
| short_writing | 0.566 [0.484, 0.652] | 0.530 | 66 |

## Joint model (all generators pooled, grouped CV)

| model | result |
|---|---|
| artifacts_lr | 0.586 [0.561, 0.611] | 0.637 |
| tfidf_char_lr | 0.547 [0.516, 0.577] | 0.517 |
| tfidf_word_lr | 0.555 [0.522, 0.589] | 0.551 |

## Transfer between generators (train -> test)

| model | direction | result |
|---|---|---|
| artifacts_lr | gpt-5-mini->nemotron | 0.629 [0.586, 0.669] | 0.722 |
| artifacts_lr | nemotron->gpt-5-mini | 0.511 [0.484, 0.539] | 0.547 |
| tfidf_char_lr | gpt-5-mini->nemotron | 0.620 [0.569, 0.669] | 0.605 |
| tfidf_char_lr | nemotron->gpt-5-mini | 0.512 [0.479, 0.545] | 0.520 |
| tfidf_word_lr | gpt-5-mini->nemotron | 0.492 [0.450, 0.538] | 0.520 |
| tfidf_word_lr | nemotron->gpt-5-mini | 0.491 [0.451, 0.528] | 0.547 |
