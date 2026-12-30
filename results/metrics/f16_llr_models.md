# Stronger language models for the likelihood ratio (f16): train only

Out-of-fold scores on the c3 train part; **the test set was not used**. Rules and definitions: docstring of `src/evaluation/llr_models.py`, fixed before the run. AUC with 95% bootstrap intervals over prompts; `Holm` = p corrected for all candidates and both generators.

Models: `qwen7b` = `Qwen/Qwen2.5-7B` in 8 bits; `dictalm2` = `dicta-il/dictalm2.0` in 8 bits; `dictalm3_1b7` = `dicta-il/DictaLM-3.0-1.7B-Base`; `llr` = `Qwen/Qwen2.5-0.5B`, as in f12.

Chosen by the rule: **f12_all**. The chosen AUC is slightly optimistic, because it is the best of 5 candidates on the same data.

| generator | features | AUC | minus f12 [95% CI] | Holm p | length-matched AUC | labels swapped: mean (range) |
|---|---|---|---|---|---|---|
| gpt-5-mini | f12 | 0.581 [0.565, 0.598] | - | - | 0.576 [0.557, 0.595] | 0.504 (0.489 to 0.518) |
| gpt-5-mini | f12_qwen7b | 0.625 [0.608, 0.643] | +0.044 [+0.026, +0.063] | 0.002 | 0.628 [0.608, 0.648] | 0.505 (0.484 to 0.521) |
| gpt-5-mini | f12_dictalm2 | 0.639 [0.621, 0.656] | +0.057 [+0.037, +0.077] | 0.002 | 0.637 [0.618, 0.657] | 0.502 (0.481 to 0.519) |
| gpt-5-mini | f12_dictalm3_1b7 | 0.621 [0.604, 0.639] | +0.040 [+0.021, +0.059] | 0.002 | 0.622 [0.602, 0.641] | 0.510 (0.490 to 0.529) |
| gpt-5-mini | f12_all | 0.661 [0.644, 0.678] | +0.080 [+0.062, +0.097] | 0.002 | 0.661 [0.642, 0.680] | 0.509 (0.485 to 0.521) |
| gpt-5-mini | llr | 0.564 [0.548, 0.580] | - | - | 0.561 [0.543, 0.579] | 0.501 (0.477 to 0.516) |
| gpt-5-mini | llr_qwen7b | 0.613 [0.596, 0.631] | - | - | 0.618 [0.599, 0.638] | 0.507 (0.481 to 0.523) |
| gpt-5-mini | llr_dictalm2 | 0.631 [0.613, 0.648] | - | - | 0.627 [0.607, 0.647] | 0.500 (0.488 to 0.512) |
| gpt-5-mini | llr_dictalm3_1b7 | 0.613 [0.596, 0.631] | - | - | 0.616 [0.597, 0.635] | 0.509 (0.479 to 0.531) |
| nemotron | f12 | 0.642 [0.626, 0.658] | - | - | 0.612 [0.594, 0.630] | 0.499 (0.478 to 0.509) |
| nemotron | f12_qwen7b | 0.667 [0.650, 0.684] | +0.025 [+0.014, +0.037] | 0.002 | 0.645 [0.625, 0.664] | 0.501 (0.477 to 0.513) |
| nemotron | f12_dictalm2 | 0.656 [0.639, 0.672] | +0.014 [+0.004, +0.024] | 0.007 | 0.626 [0.607, 0.645] | 0.499 (0.473 to 0.511) |
| nemotron | f12_dictalm3_1b7 | 0.660 [0.643, 0.676] | +0.018 [+0.008, +0.029] | 0.002 | 0.631 [0.613, 0.650] | 0.497 (0.477 to 0.509) |
| nemotron | f12_all | 0.675 [0.659, 0.691] | +0.033 [+0.022, +0.045] | 0.002 | 0.652 [0.633, 0.670] | 0.496 (0.481 to 0.508) |
| nemotron | llr | 0.587 [0.572, 0.603] | - | - | 0.582 [0.565, 0.600] | 0.500 (0.486 to 0.512) |
| nemotron | llr_qwen7b | 0.612 [0.596, 0.629] | - | - | 0.625 [0.607, 0.644] | 0.499 (0.477 to 0.513) |
| nemotron | llr_dictalm2 | 0.605 [0.590, 0.621] | - | - | 0.590 [0.572, 0.608] | 0.497 (0.483 to 0.515) |
| nemotron | llr_dictalm3_1b7 | 0.601 [0.585, 0.616] | - | - | 0.609 [0.591, 0.627] | 0.497 (0.491 to 0.502) |
