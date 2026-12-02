# hebrew-prompt-language-detection
Can you tell whether a Hebrew text from an LLM was generated from a cross-lingual prompt (English prompt + "answer in Hebrew") or from a Hebrew prompt? Paired synthetic data from several commercial LLMs, prompts drawn from existing prompt datasets; baselines, fine-tuned Hebrew BERT judges (DictaBERT/AlephBERT), LoRA and zero/few-shot LLM judges; statistical testing and a per-model detectability score. Course project, LLMs & Applications, Bar-Ilan University.

## Documentation
This repo is the single source of truth for the project. See:
- [`docs/PROJECT.md`](docs/PROJECT.md): task, data, methods, research question
- [`docs/LECTURER_SPEC.md`](docs/LECTURER_SPEC.md): the lecturer's project specification, verbatim
- [`docs/DECISIONS.md`](docs/DECISIONS.md): decision log
- [`docs/PROGRESS.md`](docs/PROGRESS.md): progress log
- [`docs/OPEN_QUESTIONS.md`](docs/OPEN_QUESTIONS.md): open questions
- [`docs/SETUP.md`](docs/SETUP.md): environment, API keys and key check
- [`docs/ROADMAP.md`](docs/ROADMAP.md): milestones, the lecturer's requirement checklist and all tasks
- [`CLAUDE.md`](CLAUDE.md): working rules for Claude sessions (both team members)

## Archive
The project's first direction (Hebrew impostor detection) is archived in [`archive/v1-impostor-detection/`](archive/v1-impostor-detection/).
