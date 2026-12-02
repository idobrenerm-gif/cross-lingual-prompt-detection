# b3: translate the 200 pilot prompts with Claude (run by Ido)

- Written: 2026-12-02 by Oren's Claude, for Ido's Claude.
- Agreed by Ido and Oren on 2026-12-02: Ido runs the full translation on his Claude plan, because he has more Claude usage left. The b3 task stays Oren's: Oren hand-checks the 30 translations and closes the task.
- **Do only what this page says.** Do not change the instruction, the model or the sample. If a step fails, or anything is unclear, stop and tell Ido; do not work around it.

## Background (read first)
- `CLAUDE.md`, then `docs/DECISIONS.md`: D-026 (Claude translates through Claude Code, not the API) and D-029 (pilot balance 67/67/66).
- Trial 3 (`results/experiment_logs/b3_trial_3_claude/notes.md` on branch `oren/b3-translation`): Claude translated the 10 trial prompts. Oren read the translations and approved them on 2026-12-02. The full run uses the same settings.

## What is already fixed
| What | Where |
|---|---|
| 200 English prompts (67 open QA, 67 brainstorm, 66 short writing) | `data/processed/b3_prompts_en.jsonl` |
| Instruction, examples and model (`claude-opus-5-5`, effort `medium`) | `configs/translation.yaml` |
| Translation code | `src/data/translate_prompts.py` (`--model claude`) |

All three are on branch `oren/b3-translation`, which is not merged into `main` yet.

## Requirements
- Run it **on Ido's own computer**, in a terminal where Claude Code is signed in with **Ido's Claude plan**. Do not run it in a cloud session: it needs Ido's sign-in.
- Check the sign-in: `claude auth status` should show `"loggedIn": true` and `"authMethod": "claude.ai"`. If not, Ido runs `claude auth login`.
- The script removes every `ANTHROPIC_*` variable before it calls Claude Code, so it never uses an API key.
- Python with `pyyaml` (in `requirements.txt`). The Claude route does not need the `openai` package.

## Steps
Run everything from the repo root.

1. Get the branch and check the tests. All tests should pass (24 on 2026-12-02); they make no real calls.
   ```bash
   git fetch origin
   git switch oren/b3-translation
   git pull --rebase
   python -m pytest -q
   ```
2. Translate all 200. It saves after every prompt, and Oren's trial took about 5 seconds per prompt.
   ```bash
   python -m src.data.translate_prompts translate --model claude --output data/processed/b3_translations.jsonl
   ```
   - The last lines show how many prompts were translated, and the automatic flags.
   - If some prompts failed, run **the same command** again. It keeps the finished translations and retries only the failed ones.
   - If it says that Claude Code used a different model, stop and tell Ido. Do not change the model.
   - Do not edit translations by hand, even if a flag looks bad. Oren reads them in the hand check.
3. Make the empty hand-check sheet for Oren (30 prompts, 10 per task type):
   ```bash
   python -m src.data.translate_prompts review-sheet --group check_1 --translations data/processed/b3_translations.jsonl --output data/samples/b3_review_check_1.csv
   ```
   Fill in nothing. Oren fills in `verdict`, `issue_type` and `comment`. The sheet leaves out the automatic flags on purpose.
4. Check the output before committing:
   - `b3_translations.jsonl` has 200 lines, every `status` is `ok`, and every `response.server_model` is `claude-opus-5-5`.
   - Count the automatic flags. Read only the prompts flagged `too_long`, `added_line_breaks` or `wrapper_text`, and write in the progress entry whether any of them looks like an answer instead of a translation. Do not fix them.
5. Commit and push to `oren/b3-translation` (not to `main`):
   ```bash
   git add data/processed/b3_translations.jsonl data/samples/b3_review_check_1.csv
   git commit -m "[Ido] Translate the 200 b3 prompts with Claude Code"
   git pull --rebase
   git push
   ```
6. Add an entry at the top of `docs/PROGRESS.md` on `main`: date, that Ido ran it on his plan, how many prompts were translated, the run time, the model and Claude Code version from the records, the flag counts, and anything unusual. Then tell Oren that the sheet is ready.

## After Ido's run (Oren)
- Oren fills in `data/samples/b3_review_check_1.csv` (30 prompts).
- If a problem repeats across many prompts: change the instruction, translate all 200 again into a new file, and check 30 new prompts (`check_2`). Do not fix single translations by hand.
- Summarize the issues, open the b3 pull request, and mark b3 done on the board.
- b5 (the pilot) uses `data/processed/b3_translations.jsonl`, and only the records with `status: ok`.

## Known limits
- Claude Code does not expose temperature or seed, so a new run can give slightly different translations. The saved file is the version we use.
- The 10 trial prompts were also used to write the instruction, so the trial can look better than the full run.
- Ido's and Oren's plans may run different Claude Code versions. The version is saved with each translation.
