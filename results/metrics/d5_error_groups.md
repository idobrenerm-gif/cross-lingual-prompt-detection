# d5: 30 errors of the d4 joint DictaBERT model, grouped by cause

Ido with Claude, 2026-12-03. Reviewed and agreed by Ido and Oren on 2026-12-03 (D-041).

## How the 30 were picked
- Model: d4 joint DictaBERT (the D-028 detectability model), scored on the c3 test set.
- Error = paired error: for one prompt and one generator, the model gives the `he_prompt` (H) answer a higher P(`en_suffix`) than the `en_suffix` (E) answer. 228 of 596 test pairs are errors (120 `gpt-5-mini`, 108 Nemotron).
- Sample: the 5 most confident errors (largest score gap) in each generator x task type cell, so 15 per generator and 10 per task type.
- Script: `python -m src.evaluation.error_sample --out results/metrics/d5_error_sample`. All 30 pairs with both prompts and both answers: `d5_error_sample.md`.

## Groups (one main cause per error)

| cause | n | `gpt-5-mini` | Nemotron | errors |
|---|---|---|---|---|
| Length or format inversion: E answer longer or more list-like than H, content parallel | 13 | 8 | 5 | E02 E03 E04 E07 E08 E12 E13 E15 E16 E18 E22 E28 E29 |
| Near-identical pair: same content, similar length, no visible cue | 10 | 4 | 6 | E01 E05 E10 E14 E17 E23 E24 E25 E26 E30 |
| Content divergence not tied to prompt language: refusal, unknown entity, different picks | 4 | 2 | 2 | E06 E11 E20 E21 |
| Translation side effect: the Hebrew prompt keeps Latin text or changes the task | 3 | 1 | 2 | E09 E19 E27 |

### 1. Length or format inversion (13)
The model has learned "longer, more structured answer = H". That holds for Nemotron (H answers are longer, d1), so when an E answer happens to be the longer one, the model flips.
- E08 `gpt-5-mini`: E "63,360 inches in a mile (1 mile = 5,280 feet; 1 foot = 12 inches)", 61 chars; H only the number, 26 chars.
- E18 Nemotron: E is a 6-item numbered list (273 chars); H is one comma-separated sentence (174 chars).
- E29 Nemotron: E outline with keywords per paragraph (268 chars); H bare headings (151 chars).
- E02 `gpt-5-mini`: E adds the English title of each show in parentheses (221 chars, 83 Latin letters) and still scores lower than H (115 chars). Length outweighs Latin letters here.

### 2. Near-identical pair (10)
Both answers say the same thing in near-identical words and length (E14 two strangers' glance, E24 pickleball, E25 inch to cm, E23 first US live broadcast). Nothing in the text separates them; these are the floor of the task, not a model fault. 6 of the 10 are Nemotron, whose answers are more formulaic.

### 3. Content divergence (4)
The two answers differ for reasons that have nothing to do with the prompt's language, and the model reads that noise.
- E11 `gpt-5-mini` short writing: E refuses ("I can't help write a persuasive message on public policy"); H complies with a hedged list. Refusals are rare and random across conditions.
- E21 Nemotron open QA: H misreads the name ("Sue Kunli Embrey") and says it does not know her (108 chars); E gives a full biography (217 chars). Also a length inversion.
- E06 `gpt-5-mini`: different picks (ancient historians vs essayists); E20 Nemotron: H adds an author to every book.

### 4. Translation side effect (3)
- E19 Nemotron: the H prompt kept "Pokemon Go" in Latin script, so the H answer opens with "Pokémon Go" and is the one with Latin letters.
- E27 Nemotron: "ip phonics" cannot be translated; the H prompt asks for the English sound "ip", and the H answer turns it into a nonsense word, while the E answer glosses English words (22 Latin letters) and still scores lower.
- E09 `gpt-5-mini`: "Delta Vacations" stays in Latin in the H prompt.

## Check beyond the 30: the length cue on all test pairs
Share of pairs where the E answer is longer than the H answer:

| model | scored on | in errors | in correct pairs |
|---|---|---|---|
| joint | `gpt-5-mini` | 0.68 (120 errors) | 0.37 |
| joint | Nemotron | 0.57 (108) | 0.14 |
| `gpt-5-mini` only | `gpt-5-mini` | 0.48 (119) | 0.50 |
| Nemotron only | Nemotron | 0.68 (97) | 0.11 |

Base rate of "E longer": `gpt-5-mini` 0.49, Nemotron 0.30. In the 30-error sample: 25 of 30.

## Reading
- The main error cause is length. The Nemotron models lean on "H is longer"; that is a real Nemotron signal (d1), so their errors are the pairs where it does not hold.
- The joint model carries the same length cue over to `gpt-5-mini`, where it is not real (d1: no length gap): its `gpt-5-mini` errors are E-longer 68% of the time, the `gpt-5-mini`-only model's 48% (no length use). So the joint model's `gpt-5-mini` score is partly Nemotron's length rule. This supports reporting per-generator models next to the joint one, and a length-controlled analysis (already planned for f tasks).
- A third of errors (near-identical pairs) have no visible cue at all: much of the task is not detectable from the text, especially for formulaic answers.
- Latin letters are not what the model keys on: in E02, E05, E09 and E27 the E answer has many more Latin letters and still loses.
- Translation side effects are few (3 of 30), but Latin text kept in the Hebrew prompt (11% of test prompts) can move Latin letters into the H answer.
- Caveat: these are test-set errors, read after the d4 model was fixed. They are for reporting (interim slide), not for tuning; any model change motivated by them must be checked on train CV (D-038, D-040).
