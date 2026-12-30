# Statistical tests and detectability score (f7)

Rules and definitions: docstring of `src/evaluation/detectability.py`, fixed before the f1 to f3 results. All intervals are 95% bootstrap intervals over prompts; `Holm` = p corrected for all methods and both generators.

**Not available yet:** Gemini judge, zero-shot, Gemini judge, few-shot.

## Detectability score

Method chosen on fold 0 of train: **DictaBERT, fine-tuned**. Score = its test AUC.

| generator | score [95% CI] |
|---|---|
| gpt-5-mini | 0.548 [0.518, 0.578] |
| nemotron | 0.615 [0.585, 0.645] |

Nemotron minus gpt-5-mini: +0.067 [+0.026, +0.108], p 0.002.

| method | fold-0 AUC, gpt-5-mini | fold-0 AUC, Nemotron |
|---|---|---|
| Length only + LR | 0.501 | 0.588 |
| 12 surface features + LR | 0.523 | 0.618 |
| TF-IDF characters + LR | 0.484 | 0.570 |
| TF-IDF words + LR | 0.476 | 0.534 |
| Perplexity, untrained Qwen | 0.501 | 0.529 |
| DictaBERT, fine-tuned | 0.535 | 0.614 |
| Qwen, DPO-like training | 0.531 | 0.570 |

## All methods on test

| generator | method | prompts | AUC [95% CI] | above chance, Holm p | minus surface features [95% CI] | p | Holm p | +0.05 excluded | McNemar, right only here / only baseline | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | Length only + LR | 298 | 0.501 [0.475, 0.528] | 1.000 | -0.032 [-0.072, +0.006] | 0.108 | 0.861 | yes | 62 / 76 | 1.000 |
| gpt-5-mini | 12 surface features + LR | 298 | 0.534 [0.506, 0.562] | 0.109 | baseline |  |  |  |  |  |
| gpt-5-mini | TF-IDF characters + LR | 298 | 0.542 [0.508, 0.575] | 0.104 | +0.008 [-0.034, +0.049] | 0.699 | 1.000 | yes | 77 / 67 | 1.000 |
| gpt-5-mini | TF-IDF words + LR | 298 | 0.510 [0.475, 0.546] | 1.000 | -0.023 [-0.068, +0.021] | 0.316 | 1.000 | yes | 77 / 82 | 1.000 |
| gpt-5-mini | Perplexity, untrained Qwen | 298 | 0.522 [0.497, 0.547] | 0.319 | -0.012 [-0.047, +0.024] | 0.529 | 1.000 | yes | 77 / 72 | 1.000 |
| gpt-5-mini | DictaBERT, fine-tuned | 298 | 0.548 [0.518, 0.578] | 0.020 | +0.014 [-0.023, +0.052] | 0.466 | 1.000 | no | 72 / 54 | 1.000 |
| gpt-5-mini | Qwen, DPO-like training | 298 | 0.506 [0.475, 0.537] | 1.000 | -0.028 [-0.069, +0.015] | 0.190 | 1.000 | yes | 65 / 74 | 1.000 |
| nemotron | Length only + LR | 298 | 0.598 [0.573, 0.623] | 0.003 | -0.011 [-0.025, +0.003] | 0.130 | 0.910 | yes | 19 / 12 | 1.000 |
| nemotron | 12 surface features + LR | 298 | 0.609 [0.581, 0.638] | 0.003 | baseline |  |  |  |  |  |
| nemotron | TF-IDF characters + LR | 298 | 0.573 [0.541, 0.606] | 0.003 | -0.036 [-0.073, +0.001] | 0.056 | 0.504 | yes | 40 / 57 | 1.000 |
| nemotron | TF-IDF words + LR | 298 | 0.546 [0.510, 0.582] | 0.083 | -0.063 [-0.105, -0.023] | 0.003 | 0.030 | yes | 43 / 73 | 0.076 |
| nemotron | Perplexity, untrained Qwen | 298 | 0.533 [0.503, 0.562] | 0.145 | -0.076 [-0.111, -0.041] | <0.001 | 0.002 | yes | 42 / 72 | 0.076 |
| nemotron | DictaBERT, fine-tuned | 298 | 0.615 [0.585, 0.645] | 0.003 | +0.006 [-0.017, +0.028] | 0.620 | 1.000 | yes | 22 / 19 | 1.000 |
| nemotron | Qwen, DPO-like training | 298 | 0.565 [0.539, 0.590] | 0.003 | -0.045 [-0.070, -0.018] | <0.001 | 0.009 | yes | 30 / 41 | 1.000 |
