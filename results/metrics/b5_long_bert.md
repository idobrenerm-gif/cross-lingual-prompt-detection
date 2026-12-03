# Fine-tuned BERT judge, grouped CV (data/raw/generations/b5_long)

Model `dicta-il/dictabert`, label 1 = `en_suffix`, label 0 = `he_prompt`, 5 folds by prompt id, settings {'epochs': 3, 'lr': 2e-05, 'batch_size': 8, 'max_length': 256, 'folds': 5, 'seed': 20261202}, device mps.

| generator | AUC [95% CI] | paired accuracy |
|---|---|---|
| gpt-5-mini | 0.505 [0.465, 0.543] | 0.520 |
| nemotron | 0.539 [0.496, 0.582] | 0.640 |
| joint | 0.544 [0.516, 0.572] | 0.595 |

## By task type

| generator | task type | AUC [95% CI] | paired accuracy |
|---|---|---|---|
| gpt-5-mini | brainstorm | 0.531 [0.466, 0.592] | 0.606 |
| gpt-5-mini | open_qa | 0.539 [0.465, 0.611] | 0.529 |
| gpt-5-mini | short_writing | 0.435 [0.360, 0.509] | 0.424 |
| nemotron | brainstorm | 0.550 [0.461, 0.650] | 0.606 |
| nemotron | open_qa | 0.574 [0.516, 0.644] | 0.735 |
| nemotron | short_writing | 0.498 [0.416, 0.579] | 0.576 |
| joint | brainstorm | 0.549 [0.508, 0.596] | 0.621 |
| joint | open_qa | 0.582 [0.524, 0.650] | 0.632 |
| joint | short_writing | 0.514 [0.468, 0.565] | 0.530 |
