# DPO-like training on fold 0 of train (f2)

Definitions: docstring of `src/evaluation/dpo_analysis.py`. One seed, 240 prompts per generator, p-values not corrected. The test set was not used.

## gpt-5-mini

| score | AUC [95% CI] | Spearman with length | AUC, lengths within 10 characters |
|---|---|---|---|
| dpo | 0.531 [0.498, 0.564] | -0.49 | 0.543 [0.496, 0.588] |
| length_lr | 0.501 [0.478, 0.525] | -1.00 | 0.494 [0.473, 0.515] |
| artifacts_lr | 0.523 [0.492, 0.555] | +0.01 | 0.501 [0.463, 0.539] |
| tfidf_char_lr | 0.484 [0.445, 0.523] | -0.11 | 0.474 [0.426, 0.523] |
| perplexity | 0.501 [0.472, 0.529] | +0.01 | 0.502 [0.463, 0.543] |
| dpo_per_token | 0.546 [0.509, 0.585] | -0.13 | 0.543 [0.498, 0.588] |
| cv_length | 0.488 [0.463, 0.513] | +0.54 |  |
| cv_length+dpo | 0.531 [0.493, 0.568] | +0.01 |  |
| cv_surface | 0.510 [0.483, 0.537] | -0.05 |  |
| cv_surface+dpo | 0.543 [0.509, 0.578] | -0.09 |  |

| difference in AUC | [95% CI] | p |
|---|---|---|
| dpo minus artifacts_lr | +0.007 [-0.039, +0.054] | 0.734 |
| dpo minus length_lr | +0.029 [-0.005, +0.064] | 0.097 |
| dpo minus tfidf_char_lr | +0.047 [-0.003, +0.098] | 0.063 |
| dpo minus perplexity | +0.030 [-0.011, +0.073] | 0.150 |
| dpo_per_token minus artifacts_lr | +0.023 [-0.025, +0.071] | 0.330 |
| cv_length+dpo minus cv_length | +0.042 [+0.001, +0.084] | 0.045 |
| cv_surface+dpo minus cv_surface | +0.033 [+0.001, +0.066] | 0.037 |

## nemotron

| score | AUC [95% CI] | Spearman with length | AUC, lengths within 10 characters |
|---|---|---|---|
| dpo | 0.570 [0.541, 0.599] | -0.61 | 0.513 [0.466, 0.561] |
| length_lr | 0.588 [0.563, 0.614] | -1.00 | 0.501 [0.476, 0.527] |
| artifacts_lr | 0.618 [0.589, 0.648] | -0.88 | 0.571 [0.535, 0.611] |
| tfidf_char_lr | 0.570 [0.531, 0.611] | -0.50 | 0.522 [0.472, 0.572] |
| perplexity | 0.529 [0.499, 0.558] | -0.08 | 0.522 [0.481, 0.563] |
| dpo_per_token | 0.549 [0.516, 0.583] | -0.20 | 0.516 [0.469, 0.565] |
| cv_length | 0.587 [0.562, 0.613] | -1.00 |  |
| cv_length+dpo | 0.584 [0.559, 0.610] | -0.94 |  |
| cv_surface | 0.616 [0.584, 0.649] | -0.71 |  |
| cv_surface+dpo | 0.611 [0.580, 0.644] | -0.67 |  |

| difference in AUC | [95% CI] | p |
|---|---|---|
| dpo minus artifacts_lr | -0.048 [-0.082, -0.015] | 0.006 |
| dpo minus length_lr | -0.018 [-0.051, +0.015] | 0.270 |
| dpo minus tfidf_char_lr | -0.001 [-0.047, +0.044] | 0.969 |
| dpo minus perplexity | +0.041 [-0.002, +0.085] | 0.060 |
| dpo_per_token minus artifacts_lr | -0.069 [-0.114, -0.024] | 0.003 |
| cv_length+dpo minus cv_length | -0.003 [-0.016, +0.011] | 0.683 |
| cv_surface+dpo minus cv_surface | -0.004 [-0.017, +0.008] | 0.479 |
