# Token-level likelihood features (f17): train only

Out-of-fold scores on the c3 train part; **the test set was not used**. Rules and definitions: docstring of `src/evaluation/token_llr.py`, fixed before the run. AUC with 95% bootstrap intervals over prompts; `Holm` = p corrected over the two generators. Sets without a Holm p are descriptive.

Model: `dicta-il/dictalm2.0` in 8 bits. Correlation of the summed token scores with the f16 totals: 0.9998 and 0.9998 given the English and the Hebrew prompt, 0.966 for the ratio.

Chosen by the rule: **f17**.

| generator | features | AUC | minus f12_all [95% CI] | Holm p | length-matched AUC | labels swapped: mean (range) |
|---|---|---|---|---|---|---|
| gpt-5-mini | f12_all | 0.661 [0.644, 0.678] | - | - | 0.661 [0.642, 0.680] | 0.509 (0.485 to 0.521) |
| gpt-5-mini | f17 | 0.672 [0.655, 0.689] | +0.011 [+0.004, +0.017] | 0.004 | 0.672 [0.652, 0.691] | 0.508 (0.482 to 0.517) |
| gpt-5-mini | f12_dictalm2 | 0.639 [0.621, 0.656] | -0.022 [-0.033, -0.011] | - | 0.637 [0.618, 0.657] | 0.502 (0.481 to 0.519) |
| gpt-5-mini | f12_dictalm2+tokens | 0.653 [0.635, 0.670] | -0.008 [-0.020, +0.005] | - | 0.651 [0.632, 0.671] | 0.501 (0.472 to 0.516) |
| gpt-5-mini | tokens | 0.626 [0.609, 0.642] | -0.035 [-0.051, -0.020] | - | 0.621 [0.601, 0.640] | 0.497 (0.479 to 0.507) |
| nemotron | f12_all | 0.675 [0.659, 0.691] | - | - | 0.652 [0.633, 0.670] | 0.496 (0.481 to 0.508) |
| nemotron | f17 | 0.676 [0.659, 0.692] | +0.001 [-0.003, +0.005] | 0.710 | 0.655 [0.636, 0.674] | 0.498 (0.481 to 0.511) |
| nemotron | f12_dictalm2 | 0.656 [0.639, 0.672] | -0.019 [-0.029, -0.009] | - | 0.626 [0.607, 0.645] | 0.499 (0.473 to 0.511) |
| nemotron | f12_dictalm2+tokens | 0.656 [0.639, 0.672] | -0.019 [-0.030, -0.009] | - | 0.628 [0.609, 0.648] | 0.500 (0.478 to 0.519) |
| nemotron | tokens | 0.615 [0.600, 0.630] | -0.060 [-0.075, -0.045] | - | 0.590 [0.571, 0.608] | 0.499 (0.486 to 0.508) |
