# e8: 30 errors of the d4 per-generator DictaBERT models, grouped by pattern

Ido's Claude, 2026-12-14. First labelling pass by Claude; **reviewed pair by pair by Ido and Oren together on 2026-12-16: 28 of 30 labels kept, 2 changed** (see "Review" below). Same method as `d5_error_groups.md`, but on the per-generator models, which give the main results; d5 used the joint model.

## Why redo d5
d5 found that the joint model carries Nemotron's length rule over to `gpt-5-mini` (E longer in 68% of its `gpt-5-mini` errors, 48% for the `gpt-5-mini`-only model). So half of the d5 sample described the joint training, not the task as the main results measure it.

## How the 30 were picked
- Models: d4 DictaBERT trained and scored per generator (`d4_dictabert_gpt-5-mini_test.jsonl`, `d4_dictabert_nemotron_test.jsonl`).
- Paired error: the model gives the `he_prompt` (H) answer a higher P(`en_suffix`) than the `en_suffix` (E) answer. 216 of 596 test pairs are errors (119 `gpt-5-mini`, 97 Nemotron; 3 ties are not counted).
- Sample: the 5 most confident errors in each generator x task type cell (15 per generator).
- Script: `python -m src.evaluation.error_sample --model per_generator --out results/metrics/e8_error_sample`. All 30 pairs: `e8_error_sample.md`. 13 of the 30 are also in the d5 sample.

## Groups (one main pattern per error)

| pattern | n | `gpt-5-mini` | Nemotron | errors |
|---|---|---|---|---|
| E answer longer or more structured than H, content parallel | 13 | 5 | 8 | E02 E06 E10 E12 E13 E16 E17 E18 E22 E26 E28 E29 E30 |
| Parallel content, no visible cue (similar length, or H longer as usual) | 14 | 8 | 6 | E01 E03 E04 E05 E07 E09 E14 E15 E19 E20 E23 E24 E25 E27 |
| Name lost in transliteration (translation side effect) | 2 | 1 | 1 | E08 E21 |
| Content divergence not tied to prompt language | 1 | 1 | 0 | E11 |

### Review (Ido and Oren, 2026-12-16)
- Rule, first yes wins: (1) a name in the prompt lost in transliteration; (2) content really differs (different examples on the same topic still count as parallel); (3) E at least 20% longer than H, or E a list and H running text (inline numbering counts as a list); (4) no visible cue, including pairs where H is the longer answer.
- Changed: E06, no cue to E longer (E is 28% longer, 86 vs 67 characters); E23, E longer to no cue (E is 17% longer, below the threshold, same structure).
- E18 and E30 are below 20% and stay in group 1 because of structure.
- Joint, not independent, and not blind: the first-pass label was shown after each choice, and was already known for a few pairs (E06, E08, E14, E15, E23, E29). No agreement score can be given.
- Note on E01: the E answer spells jalapeno by its English letters ("ג'לפנו"), a possible cue of the English prompt; H also has transliterated English, so the pair stays in "no visible cue".

### 1. E longer or more structured (13)
- E29 Nemotron: E is 5 numbered tweets with hashtags (548 chars); H is 5 plain lines (242).
- E26 Nemotron: E outline with keywords per paragraph (268); H bare headings (151). Also in d5.
- E12 `gpt-5-mini`: E is a 6-item numbered list (240); H one line (185). Also in d5.
- E17 Nemotron: E mixes English songs with invented Hebrew ones (232); H lists English titles only (174). Content differs too; length is the main pattern.
- In the Nemotron sample E is the longer answer in 15 of 15 errors; in the `gpt-5-mini` sample in 8 of 15.

### 2. Parallel content, no visible cue (14)
Same content in near-identical words (E14 Romanian sights 167 vs 166 chars, E15 coffee poem 90 vs 93, E27 rap 146 vs 145, E25 first US live broadcast), or parallel content where H is the longer answer as usual and the model is still wrong (E03, E04). Nothing in the text separates the two answers. 8 of the 14 are `gpt-5-mini`: its own model has no length rule to fail on, so its confident errors are mostly of this kind.

### 3. Name lost in transliteration (2)
- E08 `gpt-5-mini`: "Puha, New Zealand" became "פוהה"; E describes the village and the plant, H a Maori kelp bag (pōhā).
- E21 Nemotron: "Sue Kunitomi Embrey" in Hebrew letters; H reads another name and says it does not know her, E gives a biography. d5 put this pair under content divergence; the cause is the transliterated name, so it is moved here.

### 4. Content divergence (1)
- E11 `gpt-5-mini`: E refuses a persuasive policy message, H complies. Also in d5.

## Beyond the 30 (from `d5_error_groups.md`, all test pairs)
Share of pairs where E is the longer answer: Nemotron-only model 0.68 in its 97 errors vs 0.11 in correct pairs; `gpt-5-mini`-only model 0.48 in its 119 errors vs 0.50 in correct pairs.

## Reading
- Nemotron's errors are the pairs where "H is longer" does not hold. `gpt-5-mini`'s errors show no length pattern; most have no visible cue.
- Compared with d5 (joint model): the same 13 length inversions, but split 5 / 8 instead of 8 / 5. The `gpt-5-mini` length inversions of d5 came from the joint training.
- Caveat as in d5: test-set errors, a selected (most confident) sample, for reporting only (D-041). Counts show failure modes, not rates. A random sample from train out-of-fold errors with two annotators is the planned final version.
