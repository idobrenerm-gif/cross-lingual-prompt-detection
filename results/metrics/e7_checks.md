# e7 checks (reviewer-bot follow-ups)

Test pairs for reporting only (D-041). Paired accuracy = share of (prompt, generator) pairs where the E answer gets the higher P(en_suffix); 95% CI by bootstrap over pairs. near_equal = answer lengths within 10 characters.

## 1. Length control (test)

| model | generator | length_group | n | acc | ci95 |
|---|---|---|---|---|---|
| dictabert (per generator) | gpt-5-mini | all | 298 | 0.599 | [0.544, 0.653] |
| dictabert (per generator) | gpt-5-mini | H_longer | 89 | 0.652 | [0.551, 0.742] |
| dictabert (per generator) | gpt-5-mini | near_equal | 98 | 0.505 | [0.408, 0.602] |
| dictabert (per generator) | gpt-5-mini | E_longer | 111 | 0.64 | [0.550, 0.730] |
| dictabert (per generator) | nemotron | all | 298 | 0.671 | [0.617, 0.721] |
| dictabert (per generator) | nemotron | H_longer | 173 | 0.925 | [0.884, 0.960] |
| dictabert (per generator) | nemotron | near_equal | 62 | 0.452 | [0.331, 0.573] |
| dictabert (per generator) | nemotron | E_longer | 63 | 0.19 | [0.095, 0.286] |
| dictabert (joint) | gpt-5-mini | all | 298 | 0.596 | [0.539, 0.654] |
| dictabert (joint) | gpt-5-mini | H_longer | 89 | 0.82 | [0.742, 0.888] |
| dictabert (joint) | gpt-5-mini | near_equal | 98 | 0.597 | [0.500, 0.694] |
| dictabert (joint) | gpt-5-mini | E_longer | 111 | 0.414 | [0.324, 0.514] |
| dictabert (joint) | nemotron | all | 298 | 0.634 | [0.581, 0.688] |
| dictabert (joint) | nemotron | H_longer | 173 | 0.85 | [0.798, 0.902] |
| dictabert (joint) | nemotron | near_equal | 62 | 0.468 | [0.355, 0.589] |
| dictabert (joint) | nemotron | E_longer | 63 | 0.206 | [0.111, 0.302] |
| artifacts_lr (per generator) | gpt-5-mini | all | 298 | 0.547 | [0.490, 0.602] |
| artifacts_lr (per generator) | gpt-5-mini | H_longer | 89 | 0.528 | [0.427, 0.629] |
| artifacts_lr (per generator) | gpt-5-mini | near_equal | 98 | 0.5 | [0.408, 0.592] |
| artifacts_lr (per generator) | gpt-5-mini | E_longer | 111 | 0.604 | [0.514, 0.694] |
| artifacts_lr (per generator) | nemotron | all | 298 | 0.664 | [0.609, 0.715] |
| artifacts_lr (per generator) | nemotron | H_longer | 173 | 0.948 | [0.913, 0.977] |
| artifacts_lr (per generator) | nemotron | near_equal | 62 | 0.484 | [0.363, 0.613] |
| artifacts_lr (per generator) | nemotron | E_longer | 63 | 0.063 | [0.016, 0.127] |

## 2. Data quality, all kept answers (train + test)

`refusal_heuristic` is a regex on refusal openers, not a classifier. `exact_dup_across_prompts`: answer text also given to another prompt.

| generator | condition | answers | empty | refusal_heuristic | over_280 | has_latin | has_line_breaks | emoji | exact_dup_across_prompts | identical_E_H_pairs | mean_chars |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | en_suffix | 1490 | 0 | 22 | 14 | 451 | 252 | 26 | 0 | 5 | 150.4 |
| gpt-5-mini | he_prompt | 1490 | 0 | 29 | 9 | 464 | 247 | 20 | 0 | 5 | 150.2 |
| nemotron | en_suffix | 1490 | 0 | 8 | 11 | 294 | 428 | 65 | 0 | 9 | 147.3 |
| nemotron | he_prompt | 1490 | 0 | 8 | 21 | 328 | 500 | 67 | 0 | 9 | 165.2 |

## 3. Paired errors of the joint DictaBERT on the whole test set

| generator | task_type | pairs | errors | error_rate |
|---|---|---|---|---|
| gpt-5-mini | brainstorm | 99 | 42 | 0.424 |
| gpt-5-mini | open_qa | 100 | 38 | 0.38 |
| gpt-5-mini | short_writing | 99 | 40 | 0.404 |
| gpt-5-mini | all | 298 | 120 | 0.403 |
| nemotron | brainstorm | 99 | 29 | 0.293 |
| nemotron | open_qa | 100 | 30 | 0.3 |
| nemotron | short_writing | 99 | 49 | 0.495 |
| nemotron | all | 298 | 108 | 0.362 |

## 4. Translation sensitivity (test): prompts whose Hebrew translation kept Latin words

| generator | model | subset | auc | ci95 | paired_accuracy | n_answers | n_prompts |
|---|---|---|---|---|---|---|---|
| gpt-5-mini | dictabert (per generator) | all | 0.548 | [0.518, 0.579] | 0.599 | 596 | 298 |
| gpt-5-mini | dictabert (per generator) | without_latin_prompts | 0.551 | [0.518, 0.585] | 0.598 | 530 | 265 |
| gpt-5-mini | dictabert (per generator) | only_latin_prompts | 0.535 | [0.482, 0.593] | 0.606 | 66 | 33 |
| gpt-5-mini | artifacts_lr (per generator) | all | 0.534 | [0.505, 0.563] | 0.547 | 596 | 298 |
| gpt-5-mini | artifacts_lr (per generator) | without_latin_prompts | 0.535 | [0.501, 0.568] | 0.54 | 530 | 265 |
| gpt-5-mini | artifacts_lr (per generator) | only_latin_prompts | 0.519 | [0.464, 0.586] | 0.606 | 66 | 33 |
| nemotron | dictabert (per generator) | all | 0.615 | [0.585, 0.645] | 0.671 | 596 | 298 |
| nemotron | dictabert (per generator) | without_latin_prompts | 0.616 | [0.582, 0.647] | 0.668 | 530 | 265 |
| nemotron | dictabert (per generator) | only_latin_prompts | 0.615 | [0.534, 0.695] | 0.697 | 66 | 33 |
| nemotron | artifacts_lr (per generator) | all | 0.609 | [0.581, 0.636] | 0.664 | 596 | 298 |
| nemotron | artifacts_lr (per generator) | without_latin_prompts | 0.611 | [0.581, 0.641] | 0.66 | 530 | 265 |
| nemotron | artifacts_lr (per generator) | only_latin_prompts | 0.612 | [0.519, 0.709] | 0.697 | 66 | 33 |

## 5. Length-matched AUC: all models on the same pairs

Pairs whose E and H answers differ by at most `tolerance` characters; per-generator models; `minus_artifacts` = paired bootstrap AUC difference against artifacts_lr on the same answers.

| generator | tolerance | model | n_pairs | auc | ci95 | minus_artifacts | diff_ci95 | p |
|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | 5 | artifacts_lr | 60 | 0.519 | [0.449, 0.587] |  |  |  |
| gpt-5-mini | 5 | tfidf_char_lr | 60 | 0.485 | [0.409, 0.558] | -0.033 | [-0.141, 0.078] | 0.552 |
| gpt-5-mini | 5 | tfidf_word_lr | 60 | 0.478 | [0.407, 0.547] | -0.041 | [-0.150, 0.065] | 0.473 |
| gpt-5-mini | 5 | dictabert | 60 | 0.509 | [0.449, 0.571] | -0.01 | [-0.105, 0.088] | 0.835 |
| gpt-5-mini | 10 | artifacts_lr | 98 | 0.526 | [0.474, 0.577] |  |  |  |
| gpt-5-mini | 10 | tfidf_char_lr | 98 | 0.486 | [0.431, 0.544] | -0.04 | [-0.119, 0.038] | 0.349 |
| gpt-5-mini | 10 | tfidf_word_lr | 98 | 0.476 | [0.418, 0.532] | -0.05 | [-0.129, 0.027] | 0.218 |
| gpt-5-mini | 10 | dictabert | 98 | 0.513 | [0.473, 0.555] | -0.013 | [-0.082, 0.058] | 0.684 |
| gpt-5-mini | 20 | artifacts_lr | 167 | 0.524 | [0.489, 0.559] |  |  |  |
| gpt-5-mini | 20 | tfidf_char_lr | 167 | 0.525 | [0.482, 0.567] | 0.001 | [-0.054, 0.055] | 0.987 |
| gpt-5-mini | 20 | tfidf_word_lr | 167 | 0.496 | [0.450, 0.539] | -0.029 | [-0.089, 0.028] | 0.346 |
| gpt-5-mini | 20 | dictabert | 167 | 0.55 | [0.517, 0.585] | 0.025 | [-0.021, 0.073] | 0.275 |
| nemotron | 5 | artifacts_lr | 40 | 0.489 | [0.454, 0.521] |  |  |  |
| nemotron | 5 | tfidf_char_lr | 40 | 0.512 | [0.443, 0.590] | 0.023 | [-0.051, 0.107] | 0.497 |
| nemotron | 5 | tfidf_word_lr | 40 | 0.501 | [0.401, 0.610] | 0.012 | [-0.088, 0.127] | 0.82 |
| nemotron | 5 | dictabert | 40 | 0.476 | [0.423, 0.528] | -0.013 | [-0.060, 0.033] | 0.574 |
| nemotron | 10 | artifacts_lr | 62 | 0.501 | [0.472, 0.530] |  |  |  |
| nemotron | 10 | tfidf_char_lr | 62 | 0.503 | [0.439, 0.567] | 0.002 | [-0.060, 0.065] | 0.867 |
| nemotron | 10 | tfidf_word_lr | 62 | 0.512 | [0.441, 0.587] | 0.011 | [-0.063, 0.090] | 0.752 |
| nemotron | 10 | dictabert | 62 | 0.491 | [0.455, 0.526] | -0.01 | [-0.041, 0.021] | 0.562 |
| nemotron | 20 | artifacts_lr | 110 | 0.517 | [0.495, 0.540] |  |  |  |
| nemotron | 20 | tfidf_char_lr | 110 | 0.512 | [0.467, 0.560] | -0.005 | [-0.053, 0.043] | 0.832 |
| nemotron | 20 | tfidf_word_lr | 110 | 0.53 | [0.475, 0.587] | 0.013 | [-0.045, 0.075] | 0.677 |
| nemotron | 20 | dictabert | 110 | 0.513 | [0.482, 0.545] | -0.004 | [-0.035, 0.027] | 0.795 |

## 6. Near-duplicate sensitivity

Test prompts with a near-duplicate train prompt (d2 rule: answers of one generator with embedding cosine >= 0.95): 19 prompt pairs, 15 test prompts dropped.

| generator | subset | model | n_pairs | auc | ci95 | minus_artifacts | diff_ci95 | p |
|---|---|---|---|---|---|---|---|---|
| gpt-5-mini | all test | artifacts_lr | 298 | 0.534 | [0.505, 0.563] |  |  |  |
| gpt-5-mini | all test | tfidf_char_lr | 298 | 0.542 | [0.509, 0.574] | 0.008 | [-0.034, 0.049] | 0.72 |
| gpt-5-mini | all test | tfidf_word_lr | 298 | 0.51 | [0.475, 0.545] | -0.023 | [-0.070, 0.023] | 0.293 |
| gpt-5-mini | all test | dictabert | 298 | 0.548 | [0.518, 0.579] | 0.014 | [-0.024, 0.053] | 0.478 |
| gpt-5-mini | without near-dup prompts | artifacts_lr | 283 | 0.529 | [0.500, 0.559] |  |  |  |
| gpt-5-mini | without near-dup prompts | tfidf_char_lr | 283 | 0.542 | [0.507, 0.575] | 0.013 | [-0.029, 0.055] | 0.56 |
| gpt-5-mini | without near-dup prompts | tfidf_word_lr | 283 | 0.509 | [0.472, 0.545] | -0.02 | [-0.070, 0.025] | 0.407 |
| gpt-5-mini | without near-dup prompts | dictabert | 283 | 0.543 | [0.511, 0.575] | 0.014 | [-0.026, 0.055] | 0.509 |
| nemotron | all test | artifacts_lr | 298 | 0.609 | [0.581, 0.636] |  |  |  |
| nemotron | all test | tfidf_char_lr | 298 | 0.573 | [0.538, 0.605] | -0.036 | [-0.075, -0.003] | 0.039 |
| nemotron | all test | tfidf_word_lr | 298 | 0.546 | [0.508, 0.581] | -0.063 | [-0.104, -0.023] | 0.001 |
| nemotron | all test | dictabert | 298 | 0.615 | [0.585, 0.645] | 0.006 | [-0.017, 0.027] | 0.619 |
| nemotron | without near-dup prompts | artifacts_lr | 283 | 0.604 | [0.575, 0.634] |  |  |  |
| nemotron | without near-dup prompts | tfidf_char_lr | 283 | 0.571 | [0.535, 0.604] | -0.033 | [-0.073, 0.003] | 0.078 |
| nemotron | without near-dup prompts | tfidf_word_lr | 283 | 0.54 | [0.503, 0.576] | -0.064 | [-0.105, -0.022] | 0.006 |
| nemotron | without near-dup prompts | dictabert | 283 | 0.615 | [0.584, 0.647] | 0.011 | [-0.012, 0.034] | 0.368 |
