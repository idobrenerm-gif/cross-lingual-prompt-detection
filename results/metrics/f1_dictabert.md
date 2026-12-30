# DictaBERT, 3 seeds (f1)

Settings {'model': 'dicta-il/dictabert', 'epochs': 3, 'lr': 2e-05, 'batch_size': 16, 'max_length': 128}, seeds [20261202, 20261203, 20261204]. `test`: trained on all of train. `fold0`: trained on folds 1-4 of train, scored on fold 0. SD is over seeds; the interval of each run is a bootstrap over prompts.

| scored on | generator | AUC mean | SD | AUC per seed [95% CI] | paired accuracy, mean |
|---|---|---|---|---|---|
| fold0 | nemotron | 0.609 | 0.006 | 0.614 [0.580, 0.649]; 0.603 [0.572, 0.637]; 0.611 [0.578, 0.643] | 0.677 |
| fold0 | gpt-5-mini | 0.530 | 0.010 | 0.535 [0.507, 0.566]; 0.536 [0.507, 0.567]; 0.519 [0.489, 0.551] | 0.570 |
| test | nemotron | 0.616 | 0.002 | 0.615 [0.585, 0.645]; 0.614 [0.583, 0.645]; 0.618 [0.587, 0.648] | 0.679 |
| test | gpt-5-mini | 0.543 | 0.006 | 0.548 [0.518, 0.579]; 0.545 [0.519, 0.572]; 0.536 [0.508, 0.564] | 0.582 |
