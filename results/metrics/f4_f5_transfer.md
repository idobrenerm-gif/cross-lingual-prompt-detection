# Joint vs per-generator training (f4) and transfer between generators (f5)

Rules and definitions: docstring of `src/evaluation/transfer.py`, fixed before the DPO models were trained. Test AUC with 95% bootstrap intervals over prompts; `Holm` = p corrected for all methods and both generators, per question.

## f4: one joint model or one model per generator?

| method | test generator | trained on the same generator | trained on both | joint minus own [95% CI] | p | Holm p |
|---|---|---|---|---|---|---|
| Qwen, DPO-like training | gpt-5-mini | 0.506 [0.475, 0.537] | 0.499 [0.475, 0.523] | -0.007 [-0.032, +0.017] | 0.579 | 1.000 |
| Qwen, DPO-like training | nemotron | 0.565 [0.539, 0.590] | 0.566 [0.541, 0.592] | +0.001 [-0.014, +0.016] | 0.854 | 1.000 |
| DictaBERT, fine-tuned (d4) | gpt-5-mini | 0.548 [0.518, 0.578] | 0.555 [0.523, 0.587] | +0.007 [-0.025, +0.039] | 0.662 | 1.000 |
| DictaBERT, fine-tuned (d4) | nemotron | 0.615 [0.585, 0.645] | 0.610 [0.577, 0.643] | -0.005 [-0.023, +0.013] | 0.582 | 1.000 |
| 12 surface features + LR | gpt-5-mini | 0.534 [0.506, 0.562] | 0.517 [0.492, 0.543] | -0.016 [-0.045, +0.010] | 0.235 | 1.000 |
| 12 surface features + LR | nemotron | 0.609 [0.581, 0.638] | 0.599 [0.571, 0.628] | -0.010 [-0.017, -0.003] | 0.004 | 0.050 |
| Length only + LR | gpt-5-mini | 0.501 [0.475, 0.528] | 0.499 [0.472, 0.525] | -0.003 [-0.055, +0.049] | 0.913 | 1.000 |
| Length only + LR | nemotron | 0.598 [0.573, 0.623] | 0.598 [0.573, 0.623] | +0.000 [+0.000, +0.000] | 1.000 | 1.000 |
| TF-IDF characters + LR | gpt-5-mini | 0.542 [0.508, 0.575] | 0.546 [0.514, 0.577] | +0.004 [-0.021, +0.029] | 0.742 | 1.000 |
| TF-IDF characters + LR | nemotron | 0.573 [0.541, 0.606] | 0.558 [0.524, 0.591] | -0.015 [-0.039, +0.008] | 0.200 | 1.000 |
| Perplexity, untrained Qwen | gpt-5-mini | 0.522 [0.497, 0.547] | 0.478 [0.453, 0.503] | -0.044 [-0.094, +0.005] | 0.080 | 0.878 |
| Perplexity, untrained Qwen | nemotron | 0.533 [0.503, 0.562] | 0.533 [0.503, 0.562] | +0.000 [+0.000, +0.000] | 1.000 | 1.000 |

## f5: transfer matrix

| method | trained on | tested on gpt-5-mini | tested on nemotron |
|---|---|---|---|
| Qwen, DPO-like training | gpt-5-mini | 0.506 [0.475, 0.537] | 0.544 [0.512, 0.576] |
| Qwen, DPO-like training | nemotron | 0.497 [0.472, 0.523] | 0.565 [0.539, 0.590] |
| Qwen, DPO-like training | both | 0.499 [0.475, 0.523] | 0.566 [0.541, 0.592] |
| DictaBERT, fine-tuned (d4) | gpt-5-mini | 0.548 [0.518, 0.578] | not run |
| DictaBERT, fine-tuned (d4) | nemotron | not run | 0.615 [0.585, 0.645] |
| DictaBERT, fine-tuned (d4) | both | 0.555 [0.523, 0.587] | 0.610 [0.577, 0.643] |
| 12 surface features + LR | gpt-5-mini | 0.534 [0.506, 0.562] | 0.525 [0.494, 0.555] |
| 12 surface features + LR | nemotron | 0.514 [0.488, 0.541] | 0.609 [0.581, 0.638] |
| 12 surface features + LR | both | 0.517 [0.492, 0.543] | 0.599 [0.571, 0.628] |
| Length only + LR | gpt-5-mini | 0.501 [0.475, 0.528] | 0.402 [0.377, 0.427] |
| Length only + LR | nemotron | 0.499 [0.472, 0.525] | 0.598 [0.573, 0.623] |
| Length only + LR | both | 0.499 [0.472, 0.525] | 0.598 [0.573, 0.623] |
| TF-IDF characters + LR | gpt-5-mini | 0.542 [0.508, 0.575] | 0.515 [0.481, 0.548] |
| TF-IDF characters + LR | nemotron | 0.526 [0.494, 0.557] | 0.573 [0.541, 0.606] |
| TF-IDF characters + LR | both | 0.546 [0.514, 0.577] | 0.558 [0.524, 0.591] |
| Perplexity, untrained Qwen | gpt-5-mini | 0.522 [0.497, 0.547] | 0.467 [0.438, 0.497] |
| Perplexity, untrained Qwen | nemotron | 0.478 [0.453, 0.503] | 0.533 [0.503, 0.562] |
| Perplexity, untrained Qwen | both | 0.478 [0.453, 0.503] | 0.533 [0.503, 0.562] |

| method | trained on | tested on | differs from 0.5, Holm p | transfer minus own [95% CI] | p | Holm p |
|---|---|---|---|---|---|---|
| Qwen, DPO-like training | nemotron | gpt-5-mini | 1.000 | -0.009 [-0.045, +0.028] | 0.657 | 1.000 |
| Qwen, DPO-like training | gpt-5-mini | nemotron | 0.058 | -0.020 [-0.057, +0.015] | 0.261 | 1.000 |
| 12 surface features + LR | nemotron | gpt-5-mini | 1.000 | -0.020 [-0.053, +0.012] | 0.219 | 1.000 |
| 12 surface features + LR | gpt-5-mini | nemotron | 0.636 | -0.084 [-0.118, -0.050] | <0.001 | 0.002 |
| Length only + LR | nemotron | gpt-5-mini | 1.000 | -0.003 [-0.055, +0.049] | 0.913 | 1.000 |
| Length only + LR | gpt-5-mini | nemotron | 0.002 | -0.196 [-0.247, -0.147] | <0.001 | 0.002 |
| TF-IDF characters + LR | nemotron | gpt-5-mini | 0.636 | -0.016 [-0.061, +0.028] | 0.464 | 1.000 |
| TF-IDF characters + LR | gpt-5-mini | nemotron | 1.000 | -0.059 [-0.104, -0.013] | 0.010 | 0.083 |
| Perplexity, untrained Qwen | nemotron | gpt-5-mini | 0.559 | -0.044 [-0.094, +0.005] | 0.080 | 0.479 |
| Perplexity, untrained Qwen | gpt-5-mini | nemotron | 0.232 | -0.066 [-0.125, -0.007] | 0.029 | 0.203 |

## Direction of the perplexity difference

Log perplexity of the E answer minus the H answer to the same prompt.

| generator | split | E - H [95% CI] | Wilcoxon p |
|---|---|---|---|
| gpt-5-mini | train | -0.021 [-0.053, +0.013] | 0.119 |
| gpt-5-mini | test | -0.068 [-0.129, -0.008] | 0.007 |
| nemotron | train | +0.039 [+0.003, +0.078] | 0.072 |
| nemotron | test | +0.106 [+0.034, +0.180] | 0.011 |

## Do the retrained DPO models match f2?

| generator | f2 test AUC | retrained test AUC | Spearman of the two scores |
|---|---|---|---|
| gpt-5-mini | 0.506 | 0.506 | 1.000 |
| nemotron | 0.565 | 0.565 | 0.993 |
