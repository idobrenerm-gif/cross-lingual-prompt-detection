# Cross-Lingual Prompt Detection in Hebrew

Can a short Hebrew answer from an LLM reveal whether the prompt was written **in Hebrew**, or **in English with "Answer in Hebrew"** added?

Course project, *Large Language Models and Their Applications* (Dr. Alexander Apartsin), Bar-Ilan University. Team: Ido Brener, Oren Yehezkel.

## Presentations

| Milestone | View in browser | PowerPoint (with speaker notes) |
|---|---|---|
| **Interim** (2026-12-16) | [**slides/interim.pdf**](slides/interim.pdf) | [slides/interim.pptx](slides/interim.pptx) |
| Proposal (updated 2026-12-01) | [slides/proposal.pdf](slides/proposal.pdf) | [slides/proposal.pptx](slides/proposal.pptx) |
| Final (2027-01-13) | not yet | not yet |

## Status: interim results

- **Data:** 1,490 source prompts, each asked in both forms to two generators (gpt-5-mini, Nemotron 3.5 Super): 5,960 Hebrew answers, split by prompt into train and test (80/20).
- **Finding:** a weak trace. The fine-tuned judge does not yet beat a simple baseline that sees only surface features such as answer length.

| Test AUC [95% CI] | gpt-5-mini | Nemotron 3.5 Super |
|---|---|---|
| Length only | 0.501 [0.476, 0.528] | 0.598 [0.573, 0.623] |
| DictaBERT, fine-tuned | 0.548 [0.518, 0.579] | 0.615 [0.585, 0.645] |
| DictaBERT minus surface-feature baseline | +0.014 [−0.024, +0.053] | +0.006 [−0.017, +0.027] |

0.5 is chance. One training run (one seed) per generator. Sources: [`d4_dictabert.md`](results/metrics/d4_dictabert.md), [`e8_checks.md`](results/metrics/e8_checks.md).

![Test AUC with 95% CI per method and generator](visuals/result_figures/d4_auc_by_method.png)

## Where to find things

| Looking for | Go to |
|---|---|
| Task, methods and known risks | [docs/PROJECT.md](docs/PROJECT.md) |
| Related work and comparison table | [docs/RELATED_WORK.md](docs/RELATED_WORK.md) |
| Dataset card: sources, licenses, sizes, splits | [data/README.md](data/README.md) |
| Data exploration | [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) |
| DictaBERT training run | [notebooks/03_dictabert_d4_colab.ipynb](notebooks/03_dictabert_d4_colab.ipynb) |
| Baselines | [results/metrics/d3_baselines.md](results/metrics/d3_baselines.md) |
| Error analysis | [results/metrics/e8_error_groups.md](results/metrics/e8_error_groups.md) |
| All answer-only methods compared (after the interim) | [results/metrics/f7_detectability.md](results/metrics/f7_detectability.md) |
| LLM judges without training (Gemini Helium and Neon): neither is significantly better than chance | [Helium](results/metrics/f3_llm_judge.md), [Neon](results/metrics/f3_llm_judge_neon.md), [comparison](results/metrics/f3_judge_neon_vs_helium.md) |
| Joint vs per-generator training, transfer between generators | [results/metrics/f4_f5_transfer.md](results/metrics/f4_f5_transfer.md) |
| Prompt-aware detector, train part only so far | [f16](results/metrics/f16_llr_models.md), [f17](results/metrics/f17_token_llr.md) |
| Pilot study | [docs/PILOT_SUMMARY.md](docs/PILOT_SUMMARY.md) |

Folders: `src/` code, `configs/` prompts and generation settings, `data/` dataset, `results/` metrics and predictions, `visuals/` figures, `tests/` tests.

File prefixes in `results/` and `visuals/` are task codes: `b` pilot, `c` dataset, `d` analysis and first models, `e` interim checks, `f` experiments after the interim. The full list is in the [roadmap](docs/ROADMAP.md).

## Run it

```bash
git clone https://github.com/idobrenerm-gif/cross-lingual-prompt-detection.git
cd cross-lingual-prompt-detection
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
python -m src.evaluation.baselines --out results/metrics/d3_baselines   # reproduces the baseline table
```

API keys are needed only to generate new answers: [docs/SETUP.md](docs/SETUP.md).

## Team working files

[Decisions](docs/DECISIONS.md) · [Progress log](docs/PROGRESS.md) · [Open questions](docs/OPEN_QUESTIONS.md) · [Roadmap](docs/ROADMAP.md) · [Lecturer's specification](docs/LECTURER_SPEC.md) · [Rules for our Claude sessions](CLAUDE.md)

Code is under the [MIT License](LICENSE); data licenses are per source ([dataset card](data/README.md)).
