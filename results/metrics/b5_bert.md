# Fine-tuned BERT judge, grouped CV (data/raw/generations/b5_pilot)

Model `dicta-il/dictabert`, label 1 = `en_suffix`, label 0 = `he_prompt`, 5 folds by prompt id, settings {'epochs': 3, 'lr': 2e-05, 'batch_size': 16, 'max_length': 128, 'folds': 5, 'seed': 20261202}, device mps.

| generator | AUC [95% CI] | paired accuracy |
|---|---|---|
| gpt-5-mini | 0.513 [0.489, 0.536] | 0.547 |
| nemotron | 0.557 [0.526, 0.591] | 0.612 |
| joint | 0.548 [0.526, 0.569] | 0.572 |

## By task type

| generator | task type | AUC [95% CI] | paired accuracy |
|---|---|---|---|
| gpt-5-mini | brainstorm | 0.514 [0.474, 0.555] | 0.582 |
| gpt-5-mini | open_qa | 0.530 [0.486, 0.574] | 0.537 |
| gpt-5-mini | short_writing | 0.492 [0.449, 0.535] | 0.523 |
| nemotron | brainstorm | 0.598 [0.534, 0.663] | 0.627 |
| nemotron | open_qa | 0.575 [0.525, 0.631] | 0.679 |
| nemotron | short_writing | 0.510 [0.459, 0.559] | 0.530 |
| joint | brainstorm | 0.567 [0.531, 0.604] | 0.634 |
| joint | open_qa | 0.560 [0.519, 0.599] | 0.571 |
| joint | short_writing | 0.516 [0.476, 0.554] | 0.511 |
