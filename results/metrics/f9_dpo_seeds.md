# DPO-like training, 3 seeds (f9)

Qwen2.5-0.5B, settings of f2, test answers; reporting only, nothing is chosen here (D-041). Seeds 20261202, 20261203, 20261204; the first is the f2 run. SD is over seeds; the interval of each run is a bootstrap over prompts.

| trained on | scored on | AUC mean | SD | AUC per seed [95% CI] | paired accuracy, mean |
|---|---|---|---|---|---|
| gpt-5-mini | gpt-5-mini | 0.506 | 0.001 | 0.506 [0.475, 0.536]; 0.505 [0.473, 0.535]; 0.506 [0.475, 0.536] | 0.511 |
| gpt-5-mini | nemotron | 0.542 | 0.003 | 0.544 [0.512, 0.575]; 0.543 [0.510, 0.575]; 0.539 [0.507, 0.570] | 0.581 |
| nemotron | gpt-5-mini | 0.499 | 0.002 | 0.497 [0.471, 0.523]; 0.500 [0.475, 0.525]; 0.500 [0.474, 0.525] | 0.516 |
| nemotron | nemotron | 0.564 | 0.004 | 0.565 [0.540, 0.591]; 0.567 [0.542, 0.591]; 0.559 [0.534, 0.584] | 0.620 |
| joint | gpt-5-mini | 0.501 | 0.002 | 0.499 [0.473, 0.521]; 0.503 [0.478, 0.525]; 0.500 [0.474, 0.523] | 0.524 |
| joint | nemotron | 0.565 | 0.001 | 0.566 [0.540, 0.592]; 0.566 [0.540, 0.593]; 0.564 [0.538, 0.590] | 0.630 |
