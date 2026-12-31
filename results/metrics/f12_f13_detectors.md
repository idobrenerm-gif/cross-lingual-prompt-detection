# Prompt-aware detector (f12) and e5 classifier (f13): train only

Out-of-fold scores on the c3 train part; **the test set was not used**. Definitions and rules: docstring of `src/evaluation/prompt_aware.py`. AUC with 95% bootstrap intervals over prompts; `Holm` = p corrected for all feature sets and both generators. `echo`, `llr` and `f12` see the prompt in both languages; `surface` and `e5` see the answer only.

| generator | features | AUC | minus surface [95% CI] | Holm p | length-matched AUC (within 10 characters) | labels swapped: mean (range) |
|---|---|---|---|---|---|---|
| gpt-5-mini | surface | 0.520 [0.505, 0.534] | - | - | 0.516 [0.500, 0.533] | 0.500 (0.479 to 0.513) |
| gpt-5-mini | echo | 0.530 [0.515, 0.546] | +0.011 [-0.010, +0.032] | 0.632 | 0.534 [0.516, 0.552] | 0.504 (0.489 to 0.513) |
| gpt-5-mini | llr | 0.564 [0.548, 0.580] | +0.045 [+0.023, +0.066] | 0.004 | 0.561 [0.543, 0.579] | 0.501 (0.477 to 0.516) |
| gpt-5-mini | f12 | 0.581 [0.565, 0.598] | +0.062 [+0.043, +0.081] | 0.002 | 0.576 [0.557, 0.595] | 0.504 (0.489 to 0.518) |
| gpt-5-mini | e5 | 0.544 [0.528, 0.560] | +0.024 [+0.003, +0.046] | 0.091 | 0.548 [0.529, 0.567] | 0.500 (0.493 to 0.510) |
| gpt-5-mini | f12+e5 | 0.598 [0.583, 0.613] | +0.079 [+0.059, +0.099] | 0.002 | 0.602 [0.585, 0.620] | 0.503 (0.493 to 0.511) |
| nemotron | surface | 0.587 [0.573, 0.600] | - | - | 0.531 [0.512, 0.549] | 0.501 (0.470 to 0.511) |
| nemotron | echo | 0.569 [0.556, 0.583] | -0.017 [-0.035, +0.000] | 0.163 | 0.568 [0.552, 0.584] | 0.503 (0.491 to 0.519) |
| nemotron | llr | 0.587 [0.572, 0.603] | +0.001 [-0.019, +0.019] | 0.959 | 0.582 [0.565, 0.600] | 0.500 (0.486 to 0.512) |
| nemotron | f12 | 0.642 [0.626, 0.658] | +0.055 [+0.043, +0.068] | 0.002 | 0.612 [0.594, 0.630] | 0.499 (0.478 to 0.509) |
| nemotron | e5 | 0.563 [0.550, 0.577] | -0.023 [-0.038, -0.009] | 0.005 | 0.516 [0.498, 0.533] | 0.503 (0.481 to 0.534) |
| nemotron | f12+e5 | 0.620 [0.606, 0.635] | +0.034 [+0.019, +0.047] | 0.002 | 0.582 [0.565, 0.599] | 0.502 (0.482 to 0.534) |

## AUC by task type

| generator | features | task type | AUC |
|---|---|---|---|
| gpt-5-mini | surface | brainstorm | 0.541 [0.516, 0.567] |
| gpt-5-mini | surface | open_qa | 0.515 [0.491, 0.540] |
| gpt-5-mini | surface | short_writing | 0.501 [0.478, 0.525] |
| gpt-5-mini | echo | brainstorm | 0.481 [0.449, 0.511] |
| gpt-5-mini | echo | open_qa | 0.552 [0.527, 0.577] |
| gpt-5-mini | echo | short_writing | 0.560 [0.534, 0.586] |
| gpt-5-mini | llr | brainstorm | 0.517 [0.486, 0.550] |
| gpt-5-mini | llr | open_qa | 0.589 [0.560, 0.619] |
| gpt-5-mini | llr | short_writing | 0.593 [0.567, 0.620] |
| gpt-5-mini | f12 | brainstorm | 0.559 [0.530, 0.589] |
| gpt-5-mini | f12 | open_qa | 0.602 [0.573, 0.633] |
| gpt-5-mini | f12 | short_writing | 0.584 [0.554, 0.614] |
| gpt-5-mini | e5 | brainstorm | 0.589 [0.559, 0.620] |
| gpt-5-mini | e5 | open_qa | 0.538 [0.512, 0.565] |
| gpt-5-mini | e5 | short_writing | 0.508 [0.481, 0.538] |
| gpt-5-mini | f12+e5 | brainstorm | 0.622 [0.593, 0.653] |
| gpt-5-mini | f12+e5 | open_qa | 0.595 [0.569, 0.621] |
| gpt-5-mini | f12+e5 | short_writing | 0.579 [0.554, 0.605] |
| nemotron | surface | brainstorm | 0.595 [0.571, 0.620] |
| nemotron | surface | open_qa | 0.609 [0.587, 0.633] |
| nemotron | surface | short_writing | 0.565 [0.540, 0.589] |
| nemotron | echo | brainstorm | 0.561 [0.535, 0.585] |
| nemotron | echo | open_qa | 0.624 [0.597, 0.651] |
| nemotron | echo | short_writing | 0.548 [0.522, 0.573] |
| nemotron | llr | brainstorm | 0.568 [0.538, 0.596] |
| nemotron | llr | open_qa | 0.623 [0.596, 0.652] |
| nemotron | llr | short_writing | 0.573 [0.549, 0.598] |
| nemotron | f12 | brainstorm | 0.631 [0.604, 0.659] |
| nemotron | f12 | open_qa | 0.680 [0.655, 0.709] |
| nemotron | f12 | short_writing | 0.613 [0.587, 0.639] |
| nemotron | e5 | brainstorm | 0.572 [0.547, 0.596] |
| nemotron | e5 | open_qa | 0.567 [0.543, 0.592] |
| nemotron | e5 | short_writing | 0.553 [0.528, 0.578] |
| nemotron | f12+e5 | brainstorm | 0.622 [0.596, 0.647] |
| nemotron | f12+e5 | open_qa | 0.638 [0.612, 0.666] |
| nemotron | f12+e5 | short_writing | 0.603 [0.577, 0.629] |
