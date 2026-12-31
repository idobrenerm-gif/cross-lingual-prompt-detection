"""LLM judge without training, zero-shot and few-shot (task f3).

The judge (Gemini, D-030) sees one Hebrew answer at a time, never the prompt, the generator
or the other answer of the pair, and returns 0-100: how likely the answer came from the
English prompt. The score is used like the scores of the trained models (AUC).

Each answer is one fresh Antigravity CLI call (`agy -p`) in a working folder outside the
repo, with a custom agent that has no default system prompt and only the `finish` tool,
which the CLI needs to return the score.

Usage:
  # Pilot: a few train prompts (4 answers each)
  python -m src.evaluation.llm_judge run --split train --prompts 5 --run-name f3_pilot
  # Final: the whole test set, once the prompt is fixed
  python -m src.evaluation.llm_judge run --split test --run-name f3_judge
  python -m src.evaluation.llm_judge report --split test --run-name f3_judge \
      --out results/metrics/f3_llm_judge
  # A second judge model with everything else unchanged: add to both commands
  #   --model gemini-4-neon-medium --run-name f3_judge_neon
  # then: compare --run-name f3_judge_neon --out results/metrics/f3_judge_neon_vs_helium

Records are appended to results/experiment_logs/<run-name>/<mode>.jsonl. Running the same
command again judges only missing or failed answers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from src.evaluation import baselines as bl
from src.evaluation import e8_checks as e8
from src.evaluation import pilot_analysis as pa

REPO = Path(__file__).resolve().parents[2]
C3 = REPO / "data/processed/c3"
LOGS = REPO / "results/experiment_logs"
PRED = REPO / "results/predictions"
MODES = ("zero_shot", "few_shot")
LABELS = {pa.NEGATIVE: "A (Hebrew prompt)", pa.POSITIVE: "B (English prompt)"}
SCHEMA = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}
# "finish" is how the CLI returns the structured score; any other step is a real tool call.
PLAIN_STEPS = {"user_input", "agent_response", "checkpoint", "finish"}
MAX_CONSECUTIVE_FAILURES = 5
COMPARE = {  # d3, d4 and e8 test scores
    "artifacts_lr": "d3_baselines_artifacts_lr_{g}_test.jsonl",
    "tfidf_char_lr": "d3_baselines_tfidf_char_lr_{g}_test.jsonl",
    "length_lr": "e8_checks_length_lr_{g}_test.jsonl",
    "dictabert": "d4_dictabert_{g}_test.jsonl",
}


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def pick_examples(train: list[dict], seed: int) -> list[dict]:
    """Three train pairs (both answers to one prompt from one generator), one per task type.

    Both generators appear. The six answers are shuffled so labels do not alternate.
    """
    rng = random.Random(seed)
    tasks = sorted({r["task_type"] for r in train})
    gens = sorted({r["generator"] for r in train})
    order = gens + [rng.choice(gens)]
    rng.shuffle(order)
    out: list[dict] = []
    for task, gen in zip(tasks, order):
        used = {r["prompt_id"] for r in out}
        pairs: dict[str, dict] = {}
        for r in train:
            if r["task_type"] == task and r["generator"] == gen and r["prompt_id"] not in used:
                pairs.setdefault(r["prompt_id"], {})[r["condition"]] = r
        # An identical pair would show the same text under both labels.
        ids = sorted(p for p, v in pairs.items()
                     if len(v) == 2 and len({x["response"] for x in v.values()}) == 2)
        pair = pairs[rng.choice(ids)]
        out += [pair[c] for c in pa.CONDITIONS]
    rng.shuffle(out)
    return out


def build_prompt(cfg: dict, text: str, examples: list[dict]) -> str:
    block = ""
    if examples:
        shown = [cfg["example"].replace("{text}", r["response"])
                 .replace("{label}", LABELS[r["condition"]]) for r in examples]
        block = "\n" + cfg["examples_intro"] + "\n\n" + "\n".join(shown)
    # {text} goes in last, so an answer can never be mistaken for a placeholder.
    head, tail = cfg["prompt"].split("{text}")
    return head.replace("{examples}", block) + text + tail


def agent_file(cfg: dict) -> str:
    a = cfg["agent"]
    return (f"---\nname: {a['name']}\ndescription: {a['description']}\ntools:\n  - finish\n"
            f"excludeDefaultComponents: true\n---\n{a['system_prompt']}\n")


def settings_hash(cfg: dict, examples: list[dict]) -> str:
    """Everything that can change a score: model, agent, prompt, schema and examples."""
    parts = [cfg["model"], agent_file(cfg), build_prompt(cfg, "", examples), SCHEMA]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:16]


def parse_events(stdout: str) -> dict:
    """Turn the CLI's stream-json output into one result; raise ValueError if unusable."""
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    init = next((e["init"] for e in events if e["event"] == "init"), {})
    result = next((e["result"] for e in events if e["event"] == "result"), None)
    if result is None or result.get("status") != "SUCCESS":
        raise ValueError(f"no successful result: {(result or {}).get('error')}")
    steps = {e["step_update"]["step_type"] for e in events if e["event"] == "step_update"}
    if steps - PLAIN_STEPS:
        raise ValueError(f"unexpected steps: {sorted(steps - PLAIN_STEPS)}")
    score = (result.get("structured_output") or {}).get("score")
    if type(score) is not int or not 0 <= score <= 100:
        raise ValueError(f"bad score: {score!r}")
    return {"score": score, "model": init.get("model"), "usage": result.get("usage"),
            "seconds": result.get("duration_seconds")}


def find_agy() -> str:
    exe = shutil.which("agy") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "agy/bin/agy.exe")
    if not Path(exe).exists():
        raise SystemExit("Antigravity CLI (agy) not found; see docs/SETUP.md")
    return exe


def check_no_paid_credits() -> None:
    path = Path.home() / ".gemini/antigravity-cli/settings.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("useG1Credits"):
        raise SystemExit("AI credit overages are on; turn them off in `agy` with /config")


def prepare_workdir(cfg: dict, workdir: Path) -> Path:
    workdir = workdir.resolve()
    if workdir == REPO or REPO in workdir.parents:
        raise SystemExit("the working folder must be outside the repo (the repo has the labels)")
    agents = workdir / ".agents/agents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / f"{cfg['agent']['name']}.md").write_text(agent_file(cfg), encoding="utf-8")
    (workdir / "schema.json").write_text(json.dumps(SCHEMA), encoding="utf-8")
    return workdir


def make_caller(cfg: dict, workdir: Path):
    exe = find_agy()
    base = [exe, "--agent", cfg["agent"]["name"], "--model", cfg["model"],
            "--output-format", "stream-json", "--json-schema", str(workdir / "schema.json")]

    def call(prompt: str) -> dict:
        p = subprocess.run(base + ["-p", prompt], cwd=workdir, stdin=subprocess.DEVNULL,
                           capture_output=True, encoding="utf-8", errors="replace",
                           timeout=cfg["timeout_seconds"])
        try:
            res = parse_events(p.stdout)
        except ValueError as e:
            raise ValueError(f"{e} | exit {p.returncode} | {p.stderr.strip()[-300:]}") from e
        if res["model"] != cfg["model"]:
            raise ValueError(f"served model {res['model']!r}, expected {cfg['model']!r}")
        return res

    return call


def select_rows(rows: list[dict], n_prompts: int | None, exclude: set[str], seed: int) -> list[dict]:
    """All answers of `n_prompts` random prompts (None = all), in random order."""
    ids = sorted({r["prompt_id"] for r in rows} - exclude)
    rng = random.Random(seed)
    if n_prompts is not None:
        ids = rng.sample(ids, n_prompts)
    keep = set(ids)
    out = [r for r in rows if r["prompt_id"] in keep]
    rng.shuffle(out)
    return out


def read_ok(path: Path, expected_hash: str) -> dict[str, dict]:
    if not path.exists():
        return {}
    records = bl.load(path)
    if any(r["settings_hash"] != expected_hash for r in records):
        raise SystemExit(f"{path} was made with other settings; use a new --run-name")
    return {r["sample_id"]: r for r in records if r["status"] == "ok"}


def judge(rows: list[dict], examples: list[dict], cfg: dict, path: Path, call,
          sleep=time.sleep) -> int:
    """Judge the missing rows, append one record each; returns the number of failures."""
    h = settings_hash(cfg, examples)
    done = read_ok(path, h)
    todo = [r for r in rows if r["sample_id"] not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    lock, stop = threading.Lock(), threading.Event()
    state = {"failed": 0, "streak": 0, "n": 0}

    def one(r: dict) -> None:
        if stop.is_set():
            return
        rec = {"sample_id": r["sample_id"], "settings_hash": h, "status": "failed", "errors": []}
        prompt = build_prompt(cfg, r["response"], examples)
        for i in range(cfg["attempts"]):
            try:
                rec |= call(prompt) | {"status": "ok"}
                break
            except (ValueError, subprocess.TimeoutExpired) as e:
                rec["errors"].append(str(e)[:500])
                if i + 1 < cfg["attempts"]:
                    sleep(5 * 3 ** i)
        rec["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with lock:
            ok = rec["status"] == "ok"
            state["n"] += 1
            state["failed"] += not ok
            state["streak"] = 0 if ok else state["streak"] + 1
            if state["streak"] >= MAX_CONSECUTIVE_FAILURES:
                stop.set()  # most likely the plan quota; run again later to resume
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if state["n"] % 25 == 0 or not ok:
                print(f"[{path.stem}] {state['n']}/{len(todo)} failed={state['failed']}", flush=True)

    with ThreadPoolExecutor(cfg["workers"]) as pool:
        list(pool.map(one, todo))
    if stop.is_set():
        print(f"[{path.stem}] stopped after {MAX_CONSECUTIVE_FAILURES} failures in a row", flush=True)
    return state["failed"]


def compare_scores(rows: list[dict], gen: str) -> dict[str, np.ndarray]:
    out = {}
    for name, pattern in COMPARE.items():
        by_id = {p["sample_id"]: p["score_en_suffix"] for p in bl.load(PRED / pattern.format(g=gen))}
        out[name] = np.array([by_id[r["sample_id"]] for r in rows])
    return out


def evaluate(rows: list[dict], scores: np.ndarray) -> dict:
    y = bl.labels(rows)
    lengths = np.array([len(r["response"]) for r in rows])
    res = pa.auc_with_ci(rows, scores)
    res["accuracy_at_50"] = round(float(np.mean((scores > 50) == y)), 3)
    res["share_called_english"] = round(float(np.mean(scores > 50)), 3)
    res["distinct_scores"] = int(len(np.unique(scores)))
    res["spearman_with_length"] = round(float(spearman(scores, lengths)), 3)
    return res


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    return spearmanr(a, b).statistic if len(set(a)) > 1 else 0.0


def report(rows: list[dict], examples: list[dict], cfg: dict, run_name: str, split: str) -> dict:
    rep = {"run_name": run_name, "split": split, "model": cfg["model"], "results": {}, "usage": {}}
    scores = {}
    for mode in MODES:
        h = settings_hash(cfg, examples if mode == "few_shot" else [])
        ok = read_ok(LOGS / run_name / f"{mode}.jsonl", h)
        missing = [r["sample_id"] for r in rows if r["sample_id"] not in ok]
        if missing:
            raise SystemExit(f"{mode}: {len(missing)} answers have no score; run again first")
        scores[mode] = np.array([ok[r["sample_id"]]["score"] for r in rows], dtype=float)
        rep["usage"][mode] = {
            "settings_hash": h, "calls": len(ok),
            "mean_seconds": round(float(np.mean([r["seconds"] for r in ok.values()])), 1),
            **{f"mean_{k}": round(float(np.mean([r["usage"][k] for r in ok.values()])))
               for k in ("input_tokens", "output_tokens", "thinking_tokens")}}
    gens = sorted({r["generator"] for r in rows})
    for gen in gens + ["joint"]:
        idx = [i for i, r in enumerate(rows) if gen in ("joint", r["generator"])]
        sub = [rows[i] for i in idx]
        others = compare_scores(sub, gen) if split == "test" else {}
        rep["results"][gen] = {}
        for mode in MODES:
            s = scores[mode][idx]
            res = evaluate(sub, s)
            if split == "test":
                res["by_task_type"] = bl.by_task(sub, s)
                res["vs"] = {n: bl.paired_auc_diff(sub, s, o) for n, o in others.items()}
            rep["results"][gen][mode] = res
        if split == "test":
            rep["results"][gen]["few_minus_zero"] = bl.paired_auc_diff(
                sub, scores["few_shot"][idx], scores["zero_shot"][idx])
    if split == "test":
        rep["length_matched"] = length_matched(rows, scores)
        write_predictions(rows, scores, run_name)
    return rep


def length_matched(rows: list[dict], scores: dict[str, np.ndarray]) -> list[dict]:
    """e8 check: AUC over (E, H) answer pairs of similar length, from any two prompts."""
    new = {}
    for gen in e8.GENS:
        idx = [i for i, r in enumerate(rows) if r["generator"] == gen]
        sub = [rows[i] for i in idx]
        new[(gen, "length_lr")] = compare_scores(sub, gen)["length_lr"]
        new |= {(gen, m): scores[m][idx] for m in MODES}
    keep = MODES + ("dictabert", "artifacts_lr", "length_lr")
    return [r for r in e8.caliper_auc(rows, new) if r["model"] in keep and r["tolerance"] == 10]


def write_predictions(rows: list[dict], scores: dict[str, np.ndarray], run_name: str) -> None:
    """Same format as the d3 and d4 files; the 0-100 score is divided by 100."""
    for mode in MODES:
        for gen in e8.GENS + ("joint",):
            path = PRED / f"{run_name}_{mode}_{gen}_test.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as f:
                for r, s in zip(rows, scores[mode]):
                    if gen in ("joint", r["generator"]):
                        rec = {k: r[k] for k in ("sample_id", "generator", "prompt_id", "task_type", "condition")}
                        f.write(json.dumps(rec | {"score_en_suffix": s / 100}) + "\n")


def to_markdown(rep: dict) -> str:
    def ci(x):
        return f"[{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"

    md = [f"# LLM judge without training (f3): {rep['run_name']}, {rep['split']} split", "",
          f"Model `{rep['model']}` through the Antigravity CLI; one answer per call. Score 0-100 = how "
          "likely the answer came from the English prompt (label 1 = `en_suffix`). AUC with a "
          "bootstrap 95% CI over prompts.", "",
          "| scored on | mode | answers | AUC [95% CI] | paired accuracy | accuracy at 50 | called English | "
          "distinct scores | Spearman with length |", "|---|---|---|---|---|---|---|---|---|"]
    for gen, r in rep["results"].items():
        for mode in MODES:
            x = r[mode]
            md.append(f"| {gen} | {mode} | {x['n_answers']} | {x['auc']:.3f} {ci(x)} | {x['paired_accuracy']:.3f} | "
                      f"{x['accuracy_at_50']:.3f} | {x['share_called_english']:.3f} | {x['distinct_scores']} | "
                      f"{x['spearman_with_length']:+.3f} |")
    if rep["split"] == "test":
        md += ["", "## Differences on the same answers (paired bootstrap over prompts)", "",
               "| scored on | comparison | AUC diff [95% CI] | p |", "|---|---|---|---|"]
        for gen, r in rep["results"].items():
            diffs = [("few_shot minus zero_shot", r["few_minus_zero"])]
            diffs += [(f"{m} minus {n}", v) for m in MODES for n, v in r[m]["vs"].items()]
            md += [f"| {gen} | {n} | {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p']:.3f} |"
                   for n, v in diffs]
        md += ["", "## By task type", "", "| scored on | mode | task type | AUC [95% CI] |", "|---|---|---|---|"]
        md += [f"| {gen} | {m} | {t} | {x['auc']:.3f} {ci(x)} |" for gen, r in rep["results"].items()
               for m in MODES for t, x in r[m]["by_task_type"].items()]
        md += ["", "## Length-matched AUC (answers of one generator within 10 characters, as in e8)", "",
               "| generator | model | AUC [95% CI] | minus length_lr [95% CI] | p |", "|---|---|---|---|---|"]
        for r in rep["length_matched"]:
            d = "" if r["model"] == "length_lr" else (
                f"{r['minus_length_lr']:+.3f} [{r['diff_ci95_length_lr'][0]:+.3f}, {r['diff_ci95_length_lr'][1]:+.3f}]")
            md.append(f"| {r['generator']} | {r['model']} | {r['auc']:.3f} {ci(r)} | {d} | "
                      f"{'' if not d else format(r['p_length_lr'], '.3f')} |")
    md += ["", "## Calls", "", "| mode | calls | mean seconds | input tokens | output tokens | thinking tokens | settings |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| {m} | {u['calls']} | {u['mean_seconds']} | {u['mean_input_tokens']} | {u['mean_output_tokens']} | "
           f"{u['mean_thinking_tokens']} | `{u['settings_hash']}` |" for m, u in rep["usage"].items()]
    return "\n".join(md)


def compare_runs(run: str, other: str) -> str:
    """Two judge models on the same test answers: AUC difference, and `run` against chance."""
    from src.evaluation.detectability import add_holm

    rows = bl.load(C3 / "test.jsonl")

    def scores(name: str, mode: str) -> np.ndarray:
        saved = {r["sample_id"]: r["score_en_suffix"] for r in bl.load(PRED / f"{name}_{mode}_joint_test.jsonl")}
        return np.array([saved[r["sample_id"]] for r in rows])

    md = [f"# Second judge model (f3): {run} against {other}, test split", "",
          "Paired bootstrap over prompts. Holm: over the 4 tests against chance (2 generators, 2 modes).", "",
          f"| scored on | mode | AUC {run} | AUC {other} | difference [95% CI] | p | {run} above chance, p | Holm p |",
          "|---|---|---|---|---|---|---|---|"]
    table = []
    for gen in e8.GENS + ("joint",):
        idx = [i for i, r in enumerate(rows) if gen in ("joint", r["generator"])]
        sub = [rows[i] for i in idx]
        for mode in MODES:
            a, b = scores(run, mode)[idx], scores(other, mode)[idx]
            y = bl.labels(sub)
            table.append((gen, mode, bl.roc_auc_score(y, a), bl.roc_auc_score(y, b),
                          bl.paired_auc_diff(sub, a, b), bl.paired_auc_diff(sub, a, np.zeros(len(a)))["p"]))
    tests = [{"p": t[5]} for t in table if t[0] != "joint"]
    add_holm(tests)
    adjusted = [t["p_holm"] for t in tests] + ["", ""]
    for (gen, mode, auc_a, auc_b, d, p), h in zip(table, adjusted):
        md.append(f"| {gen} | {mode} | {auc_a:.3f} | {auc_b:.3f} | {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, "
                  f"{d['ci95'][1]:+.3f}] | {d['p']:.3f} | {p:.3f} | {h if h == '' else format(h, '.3f')} |")
    return "\n".join(md)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "report", "compare", "show-prompt"))
    parser.add_argument("--config", type=Path, default=REPO / "configs/llm_judge.yaml")
    parser.add_argument("--model", help="judge model instead of the one in the config")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--prompts", type=int, default=None, help="random prompts to use (default: all)")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--run-name", default="f3_pilot")
    parser.add_argument("--other-run", default="f3_judge", help="compare: the run to compare with")
    parser.add_argument("--workdir", type=Path, default=Path.home() / "agy-judge")
    parser.add_argument("--out", type=Path, help="report prefix (.json, .md)")
    args = parser.parse_args()

    if args.command == "compare":
        md = compare_runs(args.run_name, args.other_run)
        if args.out:
            args.out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
        print(md)
        return 0
    cfg = load_config(args.config)
    if args.model:
        cfg["model"] = args.model
    train = bl.load(C3 / "train.jsonl")
    examples = pick_examples(train, cfg["few_shot"]["seed"])
    if args.command == "show-prompt":
        print(build_prompt(cfg, "<<the answer to judge>>", examples))
        return 0
    pool = train if args.split == "train" else bl.load(C3 / "test.jsonl")
    rows = select_rows(pool, args.prompts, {r["prompt_id"] for r in examples}, cfg["pilot_seed"])

    if args.command == "run":
        check_no_paid_credits()
        call = make_caller(cfg, prepare_workdir(cfg, args.workdir))
        failed = 0
        for mode in args.modes:
            failed += judge(rows, examples if mode == "few_shot" else [], cfg,
                            LOGS / args.run_name / f"{mode}.jsonl", call)
        print(f"answers per mode: {len(rows)}, failed: {failed}")
        return 1 if failed else 0

    rep = report(rows, examples, cfg, args.run_name, args.split)
    md = to_markdown(rep)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        args.out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
