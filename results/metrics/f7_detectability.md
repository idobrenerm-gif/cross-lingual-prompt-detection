# Statistical tests and detectability score (f7)

Rules and definitions: docstring of `src/evaluation/detectability.py`, fixed before the f1 to f3 results. All intervals are 95% bootstrap intervals over prompts; `Holm` = p corrected for all methods and both generators.

**Not available yet:** DictaBERT, fine-tuned, Qwen, DPO-like training, Gemini judge, zero-shot, Gemini judge, few-shot.

## Detectability score (provisional: DictaBERT or DPO is not in yet)

Method chosen on fold 0 of train: **12 surface features + LR**. Score = its test AUC.

| generator | score [95% CI] |
|---|---|
| gpt-5-mini | 0.534 [0.506, 0.562] |
| nemotron | 0.609 [0.581, 0.638] |

Nemotron minus gpt-5-mini: +0.075 [+0.035, +0.116], p <0.001.

| method | fold-0 AUC, gpt-5-mini | fold-0 AUC, Nemotron |
|---|---|---|
| Length only + LR | 0.501 | 0.588 |
| 12 surface features + LR | 0.523 | 0.618 |
| TF-IDF characters + LR | 0.484 | 0.570 |
| TF-IDF words + LR | 0.476 | 0.534 |
| Perplexity, untrained Qwen | 0.501 | 0.529 |
| Qwen, DPO-like training | 0.531 | 0.570 |

## All methods on test

| generator | method | prompts | AUC [95% CI] | above chance, Holm p | minus surface features [95% CI] | p | Holm p | +0.05 excluded | McNemar, right only here / only baseline | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | Length only + LR | 298 | 0.501 [0.475, 0.528] | 1.000 | -0.032 [-0.072, +0.006] | 0.108 | 0.538 | yes | 62 / 76 | 1.000 |
| gpt-5-mini | 12 surface features + LR | 298 | 0.534 [0.506, 0.562] | 0.091 | baseline |  |  |  |  |  |
| gpt-5-mini | TF-IDF characters + LR | 298 | 0.542 [0.508, 0.575] | 0.089 | +0.008 [-0.034, +0.049] | 0.699 | 1.000 | yes | 77 / 67 | 1.000 |
| gpt-5-mini | TF-IDF words + LR | 298 | 0.510 [0.475, 0.546] | 1.000 | -0.023 [-0.068, +0.021] | 0.316 | 0.949 | yes | 77 / 82 | 1.000 |
| gpt-5-mini | Perplexity, untrained Qwen | 298 | 0.522 [0.497, 0.547] | 0.239 | -0.012 [-0.047, +0.024] | 0.529 | 1.000 | yes | 77 / 72 | 1.000 |
| nemotron | Length only + LR | 298 | 0.598 [0.573, 0.623] | 0.002 | -0.011 [-0.025, +0.003] | 0.130 | 0.538 | yes | 19 / 12 | 1.000 |
| nemotron | 12 surface features + LR | 298 | 0.609 [0.581, 0.638] | 0.002 | baseline |  |  |  |  |  |
| nemotron | TF-IDF characters + LR | 298 | 0.573 [0.541, 0.606] | 0.002 | -0.036 [-0.073, +0.001] | 0.056 | 0.336 | yes | 40 / 57 | 0.623 |
| nemotron | TF-IDF words + LR | 298 | 0.546 [0.510, 0.582] | 0.073 | -0.063 [-0.105, -0.023] | 0.003 | 0.021 | yes | 43 / 73 | 0.051 |
| nemotron | Perplexity, untrained Qwen | 298 | 0.533 [0.503, 0.562] | 0.116 | -0.076 [-0.111, -0.041] | <0.001 | 0.002 | yes | 42 / 72 | 0.051 |
