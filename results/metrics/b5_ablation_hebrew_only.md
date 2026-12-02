# Pilot analysis (data/raw/generations/b5_pilot + data/raw/generations/b5_ablation)

Label 1 = `en_suffix` (English prompt + "Answer in Hebrew"), label 0 = `he_prompt_no_lang` (prompts with a non-Hebrew answer dropped). 5-fold cross-validation grouped by prompt id; AUC with a 2000-sample bootstrap 95% CI over prompts; paired accuracy = share of prompts where the English-prompt answer gets the higher score.

## gpt-5-mini

### Data quality

| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|
| he_prompt_no_lang | 200 | 200 | 2 | 1 | 64 | 8 | 34 | 5 | 155.3 | 154.5 | 0 |
| en_suffix | 200 | 200 | 1 | 2 | 54 | 6 | 32 | 5 | 153.3 | 158.0 | 0 |

### Paired differences (en_suffix minus he_prompt_no_lang answer, Wilcoxon signed-rank)

| feature | mean he_prompt_no_lang | mean en_suffix | mean diff | p |
|---|---|---|---|---|
| chars | 156.7849 | 154.7849 | -2.0 | 0.78 |
| words | 26.4247 | 26.0699 | -0.3548 | 1 |
| latin_ratio | 0.0294 | 0.0265 | -0.0029 | 0.68 |
| hebrew_ratio | 0.7315 | 0.7392 | 0.0077 | 0.062 |
| digit_ratio | 0.0099 | 0.0085 | -0.0014 | 0.16 |
| emoji | 0.0376 | 0.0269 | -0.0108 | 0.78 |
| line_breaks | 0.7634 | 0.7581 | -0.0054 | 0.9 |
| markdown | 0.0269 | 0.0269 | 0.0 | 1 |
| numbered_list | 0.0484 | 0.0269 | -0.0215 | 0.57 |
| comma_ratio | 0.0205 | 0.0214 | 0.0009 | 0.43 |
| final_punct | 0.8441 | 0.8333 | -0.0108 | 0.79 |
| over_280 | 0.0054 | 0.0108 | 0.0054 | 0.88 |

### Classifiers (AUC [95% CI] | paired accuracy)

| model | result |
|---|---|
| artifacts_lr | 0.486 [0.451, 0.519] | 0.427 |
| tfidf_char_lr | 0.508 [0.460, 0.555] | 0.548 |
| tfidf_word_lr | 0.503 [0.455, 0.554] | 0.476 |

### By task type (tfidf_char_lr)

| task type | result | prompts |
|---|---|---|
| brainstorm | 0.494 [0.413, 0.578] | 0.492 | 59 |
| open_qa | 0.522 [0.438, 0.605] | 0.609 | 64 |
| short_writing | 0.508 [0.432, 0.586] | 0.540 | 63 |

## nemotron

### Data quality

| condition | samples | ok | no Hebrew | over 280 | with Latin | emoji | multi-line | markdown | mean chars | median chars | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|
| he_prompt_no_lang | 200 | 200 | 46 | 7 | 76 | 20 | 66 | 17 | 175.7 | 174.5 | 5 |
| en_suffix | 200 | 200 | 0 | 1 | 31 | 15 | 61 | 7 | 150.0 | 146.5 | 4 |

### Paired differences (en_suffix minus he_prompt_no_lang answer, Wilcoxon signed-rank)

| feature | mean he_prompt_no_lang | mean en_suffix | mean diff | p |
|---|---|---|---|---|
| chars | 168.1711 | 146.9276 | -21.2434 | 4.1e-08 |
| words | 29.0855 | 25.4737 | -3.6118 | 1.9e-07 |
| latin_ratio | 0.0195 | 0.0137 | -0.0057 | 0.72 |
| hebrew_ratio | 0.7281 | 0.7449 | 0.0168 | 0.00024 |
| digit_ratio | 0.0131 | 0.0126 | -0.0006 | 0.23 |
| emoji | 0.1053 | 0.0658 | -0.0395 | 0.35 |
| line_breaks | 1.8487 | 1.2829 | -0.5658 | 0.069 |
| markdown | 0.0724 | 0.0395 | -0.0329 | 0.44 |
| numbered_list | 0.1053 | 0.0855 | -0.0197 | 0.65 |
| comma_ratio | 0.0182 | 0.0176 | -0.0006 | 0.36 |
| final_punct | 0.75 | 0.7961 | 0.0461 | 0.31 |
| over_280 | 0.0197 | 0.0 | -0.0197 | 0.63 |

### Classifiers (AUC [95% CI] | paired accuracy)

| model | result |
|---|---|
| artifacts_lr | 0.598 [0.564, 0.635] | 0.753 |
| tfidf_char_lr | 0.504 [0.459, 0.549] | 0.533 |
| tfidf_word_lr | 0.509 [0.460, 0.563] | 0.533 |

### By task type (tfidf_word_lr)

| task type | result | prompts |
|---|---|---|
| brainstorm | 0.553 [0.462, 0.642] | 0.580 | 44 |
| open_qa | 0.499 [0.420, 0.576] | 0.454 | 54 |
| short_writing | 0.488 [0.383, 0.596] | 0.574 | 54 |

## Joint model (all generators pooled, grouped CV)

| model | result |
|---|---|
| artifacts_lr | 0.545 [0.523, 0.567] | 0.633 |
| tfidf_char_lr | 0.485 [0.451, 0.517] | 0.477 |
| tfidf_word_lr | 0.484 [0.452, 0.517] | 0.479 |

## Transfer between generators (train -> test)

| model | direction | result |
|---|---|---|
| artifacts_lr | gpt-5-mini->nemotron | 0.573 [0.535, 0.613] | 0.661 |
| artifacts_lr | nemotron->gpt-5-mini | 0.503 [0.472, 0.535] | 0.546 |
| tfidf_char_lr | gpt-5-mini->nemotron | 0.507 [0.453, 0.561] | 0.500 |
| tfidf_char_lr | nemotron->gpt-5-mini | 0.513 [0.470, 0.557] | 0.511 |
| tfidf_word_lr | gpt-5-mini->nemotron | 0.497 [0.449, 0.544] | 0.520 |
| tfidf_word_lr | nemotron->gpt-5-mini | 0.480 [0.433, 0.526] | 0.468 |
