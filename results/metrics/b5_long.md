# Pilot analysis (data/raw/generations/b5_long)

Label 1 = `en_suffix` (English prompt + "Answer in Hebrew"), label 0 = `he_prompt`. 5-fold cross-validation grouped by prompt id; AUC with a 2000-sample bootstrap 95% CI over prompts; paired accuracy = share of prompts where the English-prompt answer gets the higher score.

## gpt-5-mini

### Data quality

| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|
| he_prompt | 100 | 100 | 0 | 8 | 31 | 5 | 27 | 7 | 192.9 | 200.0 | 0 |
| en_suffix | 100 | 100 | 1 | 8 | 29 | 6 | 27 | 6 | 181.7 | 183.0 | 2 |

### Paired differences (en_suffix minus he_prompt answer, Wilcoxon signed-rank)

| feature | mean he_prompt | mean en_suffix | mean diff | p |
|---|---|---|---|---|
| chars | 192.9 | 181.7 | -11.2 | 0.029 |
| words | 32.69 | 30.38 | -2.31 | 0.0075 |
| latin_ratio | 0.0524 | 0.0468 | -0.0056 | 0.58 |
| hebrew_ratio | 0.7016 | 0.6999 | -0.0017 | 0.73 |
| digit_ratio | 0.0104 | 0.0123 | 0.0019 | 0.33 |
| emoji | 0.05 | 0.06 | 0.01 | 0.85 |
| line_breaks | 1.72 | 1.56 | -0.16 | 0.61 |
| markdown | 0.07 | 0.06 | -0.01 | 0.85 |
| numbered_list | 0.05 | 0.06 | 0.01 | 0.85 |
| comma_ratio | 0.0186 | 0.0169 | -0.0017 | 0.25 |
| final_punct | 0.77 | 0.78 | 0.01 | 0.85 |
| over_280 | 0.08 | 0.08 | 0.0 | 1 |

### Classifiers (AUC [95% CI] | paired accuracy)

| model | result |
|---|---|
| artifacts_lr | 0.497 [0.455, 0.540] | 0.520 |
| tfidf_char_lr | 0.558 [0.498, 0.620] | 0.530 |
| tfidf_word_lr | 0.544 [0.485, 0.607] | 0.540 |

### By task type (tfidf_char_lr)

| task type | result | prompts |
|---|---|---|
| brainstorm | 0.567 [0.473, 0.664] | 0.576 | 33 |
| open_qa | 0.574 [0.463, 0.689] | 0.500 | 34 |
| short_writing | 0.554 [0.431, 0.676] | 0.515 | 33 |

## nemotron

### Data quality

| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|
| he_prompt | 100 | 100 | 0 | 51 | 25 | 11 | 53 | 13 | 274.8 | 282.0 | 0 |
| en_suffix | 100 | 100 | 0 | 31 | 22 | 11 | 50 | 13 | 227.7 | 225.0 | 0 |

### Paired differences (en_suffix minus he_prompt answer, Wilcoxon signed-rank)

| feature | mean he_prompt | mean en_suffix | mean diff | p |
|---|---|---|---|---|
| chars | 274.76 | 227.71 | -47.05 | 4.3e-08 |
| words | 47.48 | 39.87 | -7.61 | 2e-07 |
| latin_ratio | 0.0273 | 0.0283 | 0.001 | 0.91 |
| hebrew_ratio | 0.7154 | 0.7136 | -0.0018 | 0.79 |
| digit_ratio | 0.0123 | 0.0169 | 0.0046 | 0.0059 |
| emoji | 0.11 | 0.11 | 0.0 | 1 |
| line_breaks | 4.23 | 3.42 | -0.81 | 0.0048 |
| markdown | 0.13 | 0.13 | 0.0 | 1 |
| numbered_list | 0.24 | 0.21 | -0.03 | 0.6 |
| comma_ratio | 0.0147 | 0.0135 | -0.0012 | 0.0082 |
| final_punct | 0.77 | 0.69 | -0.08 | 0.16 |
| over_280 | 0.51 | 0.31 | -0.2 | 0.0017 |

### Classifiers (AUC [95% CI] | paired accuracy)

| model | result |
|---|---|
| artifacts_lr | 0.619 [0.574, 0.664] | 0.760 |
| tfidf_char_lr | 0.569 [0.514, 0.624] | 0.580 |
| tfidf_word_lr | 0.540 [0.472, 0.603] | 0.545 |

### By task type (tfidf_char_lr)

| task type | result | prompts |
|---|---|---|
| brainstorm | 0.610 [0.527, 0.704] | 0.636 | 33 |
| open_qa | 0.542 [0.432, 0.642] | 0.559 | 34 |
| short_writing | 0.566 [0.474, 0.657] | 0.545 | 33 |

## Joint model (all generators pooled, grouped CV)

| model | result |
|---|---|
| artifacts_lr | 0.560 [0.530, 0.591] | 0.650 |
| tfidf_char_lr | 0.549 [0.513, 0.587] | 0.600 |
| tfidf_word_lr | 0.555 [0.512, 0.599] | 0.562 |

## Transfer between generators (train -> test)

| model | direction | result |
|---|---|---|
| artifacts_lr | gpt-5-mini->nemotron | 0.533 [0.478, 0.591] | 0.600 |
| artifacts_lr | nemotron->gpt-5-mini | 0.527 [0.484, 0.571] | 0.520 |
| tfidf_char_lr | gpt-5-mini->nemotron | 0.568 [0.513, 0.622] | 0.630 |
| tfidf_char_lr | nemotron->gpt-5-mini | 0.566 [0.517, 0.621] | 0.590 |
| tfidf_word_lr | gpt-5-mini->nemotron | 0.567 [0.507, 0.624] | 0.600 |
| tfidf_word_lr | nemotron->gpt-5-mini | 0.594 [0.526, 0.665] | 0.610 |
