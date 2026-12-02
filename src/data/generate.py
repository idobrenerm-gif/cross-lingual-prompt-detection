"""Generate model answers for both prompt conditions and log everything (task b4).

Each source prompt is sent in two main conditions (D-017, wording from D-024):
- he_prompt: the Hebrew translation + the Hebrew length instruction + "ענה בעברית."
- en_suffix: the English prompt + the English length instruction + "Answer in Hebrew."
The ablation he_prompt_no_lang (the D-022 Hebrew form, without "ענה בעברית.") is not
part of the default run; generate it with --conditions he_prompt_no_lang.

Every answer is saved as one JSONL record with what is needed to reproduce it:
prompt id, condition, the exact prompt text and messages, the generator, the
requested and the served model version, the sampling settings, the answer, the
finish reason, token usage, every attempt (including failures), timestamps, a
settings hash and the code commit.

Usage (from the repo root):
    # 1. Join the English sample with the b3 translations (status "ok" only).
    python -m src.data.generate build-inputs \
        --sample data/processed/b3_prompts_en.jsonl \
        --translations data/processed/b3_translations.jsonl \
        --output data/processed/b4_inputs.jsonl

    # 2. Check the prompts without calling any API.
    python -m src.data.generate run --inputs data/processed/b4_inputs.jsonl \
        --run-name pilot --dry-run

    # 3. Generate. Output: data/raw/generations/<run-name>/<generator>.jsonl
    python -m src.data.generate run --inputs data/processed/b4_inputs.jsonl \
        --run-name pilot [--generators gpt-5-mini,gemini] [--limit 5]

Running the same command again keeps the successful samples and retries only
missing or failed ones. Records are appended; when a sample appears more than
once, the last record counts. A file made with other settings (model, sampling
or prompt wording) is never mixed: the run stops instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Callable

import yaml

from src.utils.check_api_keys import _mask_secrets

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "generation.yaml"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data" / "raw" / "generations"

CONDITIONS = ("he_prompt", "en_suffix")
ABLATION_CONDITIONS = ("he_prompt_no_lang",)
FINAL_PUNCTUATION = (".", "?", "!")
NORMAL_FINISH = {"stop", "STOP", "end_turn"}
SDK_PACKAGES = {
    "azure_openai": "openai",
    "openai_compatible": "openai",
    "gemini": "google-genai",
    "anthropic": "anthropic",
}
# Inline reasoning some open models emit (Qwen: <think>, Gemma: <thought>).
THINK_BLOCK = re.compile(r"<(think|thought)>.*?</\1>\s*", re.DOTALL)

HEBREW = re.compile(r"[א-ת]")
LATIN = re.compile(r"[A-Za-z]")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")

# Takes the chat messages and returns a dict with: text, finish_reason,
# returned_model, usage, provider_meta.
CallModel = Callable[[list[dict]], dict]


class StopGenerator(RuntimeError):
    """An error that makes further calls to this generator pointless."""


class PinError(StopGenerator):
    """The API served a model other than the pinned one."""


class QuotaExhausted(StopGenerator):
    """A daily quota is used up; every further call would fail and waste attempts."""


DAILY_QUOTA = re.compile(r"per\s*day", re.IGNORECASE)


class AccessDenied(StopGenerator):
    """The account has no access (bad key, no subscription); retrying cannot help."""


ACCESS_DENIED = re.compile(r"Error code: (401|402|403)\b")


def is_access_error(exc: Exception) -> bool:
    return bool(ACCESS_DENIED.search(str(exc)))


def is_daily_quota_error(exc: Exception) -> bool:
    text = str(exc)
    return ("429" in text or "RESOURCE_EXHAUSTED" in text) and bool(DAILY_QUOTA.search(text))


# ---------------------------------------------------------------- utilities

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: Path = CONFIG_PATH, template: str | None = None) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if template:  # e.g. configs/prompt_template_500.yaml for the length variation
        config["template_config"] = template
    template_path = REPO_ROOT / config["template_config"]
    config["template"] = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    return config


def code_version() -> dict:
    """Current git commit and whether tracked files have uncommitted changes."""
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD") or None,
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def sdk_version(provider: str) -> str | None:
    try:
        return metadata.version(SDK_PACKAGES[provider])
    except (KeyError, metadata.PackageNotFoundError):
        return None


# ---------------------------------------------------------------- prompts

def ensure_final_punctuation(text: str) -> str:
    """Add "." when the prompt does not end with ".", "?" or "!" (b2 note)."""
    text = text.strip()
    return text if text.endswith(FINAL_PUNCTUATION) else text + "."


def build_prompt(item: dict, condition: str, template: dict) -> str:
    templates = template["templates"]
    length = template["length_instruction"]
    if condition == "he_prompt":
        return templates["he_prompt"].format(
            prompt=ensure_final_punctuation(item["prompt_he"]),
            length_he=length["he"],
            suffix_he=template["answer_in_hebrew_suffix_he"],
        )
    if condition == "he_prompt_no_lang":
        return templates["he_prompt_no_lang"].format(
            prompt=ensure_final_punctuation(item["prompt_he"]), length_he=length["he"]
        )
    if condition == "en_suffix":
        return templates["en_suffix"].format(
            prompt=ensure_final_punctuation(item["prompt_en"]),
            length_en=length["en"],
            suffix=template["answer_in_hebrew_suffix"],
        )
    raise ValueError(f"unknown condition: {condition}")


def sample_id(prompt_id: str, condition: str, generator: str, replicate: int) -> str:
    return f"{prompt_id}__{condition}__{generator}__r{replicate}"


def generator_settings(generator: dict) -> dict:
    """The settings that define a generator's output (no worker or rate limits)."""
    keys = ("provider", "model", "base_url", "deployment_env", "expected_model", "params")
    return {k: generator.get(k) for k in keys}


def settings_hash(generator: dict, config: dict) -> str:
    payload = {
        "generator": generator_settings(generator),
        "template": config["template"],
        "max_attempts": config["max_attempts"],
    }
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))[:16]


def text_checks(text: str | None) -> dict | None:
    """Simple flags for the pilot check. They never change or drop a sample."""
    if text is None:
        return None
    hebrew = len(HEBREW.findall(text))
    latin = len(LATIN.findall(text))
    return {
        "chars": len(text),
        "hebrew_letters": hebrew,
        "latin_letters": latin,
        "no_hebrew": hebrew == 0,
        "over_280": len(text) > 280,
        "emoji": bool(EMOJI.search(text)),
        "line_breaks": text.count("\n"),
    }


# ---------------------------------------------------------------- providers

def build_caller(generator: dict) -> CallModel:
    """Create a client for one generator. Retries are handled by this script,
    so the SDKs' own retries are switched off."""
    provider = generator["provider"]
    params = dict(generator.get("params") or {})
    timeout = generator.get("timeout_seconds", 180)

    if provider == "azure_openai":
        from openai import OpenAI

        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].strip().rstrip("/")
        client = OpenAI(
            base_url=f"{endpoint}/openai/v1/",
            api_key=os.environ["AZURE_OPENAI_API_KEY"].strip(),
            max_retries=0,
            timeout=timeout,
        )
        deployment = os.environ[generator["deployment_env"]].strip()

        def call(messages: list[dict]) -> dict:
            resp = client.chat.completions.create(
                model=deployment, messages=messages, **params
            )
            choice = resp.choices[0]
            return {
                "text": choice.message.content or "",
                "finish_reason": choice.finish_reason,
                "returned_model": resp.model,
                "usage": resp.usage.model_dump(mode="json") if resp.usage else {},
                "provider_meta": {
                    "deployment": deployment,
                    "response_id": resp.id,
                    "system_fingerprint": resp.system_fingerprint,
                    "refusal": choice.message.refusal,
                },
            }

        return call

    if provider == "openai_compatible":
        # Any OpenAI-compatible chat API (e.g. Mistral, Groq): base URL and the
        # name of the key variable come from the config.
        from openai import OpenAI

        model = generator.get("model")
        if not model:
            raise ValueError(
                f"{provider}: set 'model' in the config (list ids with python -m src.utils.list_models)"
            )
        client = OpenAI(
            # The base URL may contain ${VAR} (e.g. a Cloudflare account id from .env).
            base_url=os.path.expandvars(generator["base_url"]),
            api_key=os.environ[generator["api_key_env"]].strip(),
            max_retries=0,
            timeout=timeout,
        )

        def call(messages: list[dict]) -> dict:
            resp = client.chat.completions.create(model=model, messages=messages, **params)
            choice = resp.choices[0]
            raw = choice.message.content or ""
            # Some open reasoning models put their reasoning inline; keep the answer only.
            text = THINK_BLOCK.sub("", raw).strip()
            return {
                "text": text,
                "finish_reason": choice.finish_reason,
                "returned_model": resp.model,
                "usage": resp.usage.model_dump(mode="json") if resp.usage else {},
                "provider_meta": {
                    "base_url": generator["base_url"],
                    "response_id": resp.id,
                    "think_block_removed": text != raw.strip(),
                },
            }

        return call

    if provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"].strip(),
            http_options=types.HttpOptions(timeout=timeout * 1000),
        )
        level = params.pop("thinking_level", None)
        config = types.GenerateContentConfig(
            **params,
            thinking_config=types.ThinkingConfig(thinking_level=level.upper()) if level else None,
        )
        model = generator["model"]

        def call(messages: list[dict]) -> dict:
            contents = [
                types.Content(role="user", parts=[types.Part(text=m["content"])])
                for m in messages
            ]
            resp = client.models.generate_content(model=model, contents=contents, config=config)
            candidate = resp.candidates[0] if resp.candidates else None
            # Answer text only; thought parts are not included.
            text = "".join(
                part.text or ""
                for part in ((candidate.content.parts or []) if candidate and candidate.content else [])
                if not part.thought
            )
            feedback = resp.prompt_feedback
            return {
                "text": text,
                "finish_reason": candidate.finish_reason.name if candidate and candidate.finish_reason else None,
                "returned_model": resp.model_version,
                "usage": resp.usage_metadata.model_dump(mode="json", exclude_none=True)
                if resp.usage_metadata else {},
                "provider_meta": {
                    "response_id": resp.response_id,
                    "prompt_feedback": feedback.model_dump(mode="json", exclude_none=True)
                    if feedback else None,
                },
            }

        return call

    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"].strip(), max_retries=0, timeout=timeout
        )
        model = generator["model"]

        def call(messages: list[dict]) -> dict:
            resp = client.messages.create(model=model, messages=messages, **params)
            return {
                "text": "".join(b.text for b in resp.content if b.type == "text"),
                "finish_reason": resp.stop_reason,
                "returned_model": resp.model,
                "usage": resp.usage.model_dump(mode="json"),
                "provider_meta": {"response_id": resp.id},
            }

        return call

    raise ValueError(f"unknown provider: {provider}")


class Throttle:
    """Keeps at least min_interval seconds between the starts of two calls."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self.lock = threading.Lock()
        self.last = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self.lock:
            delay = self.last + self.min_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last = time.monotonic()


# ---------------------------------------------------------------- generation

def generate_one(
    item: dict,
    condition: str,
    replicate: int,
    generator_key: str,
    generator: dict,
    call: CallModel,
    config: dict,
    shash: str,
    run_info: dict,
    throttle: Throttle | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    prompt_text = build_prompt(item, condition, config["template"])
    messages = [{"role": "user", "content": prompt_text}]
    expected = generator.get("expected_model")
    backoff = config.get("retry_backoff_seconds") or [0]
    max_attempts = config["max_attempts"]

    attempts: list[dict] = []
    final: dict | None = None
    for n in range(1, max_attempts + 1):
        if throttle:
            throttle.wait()
        started, t0 = utc_now(), time.monotonic()
        result, error = None, None
        try:
            result = call(messages)
            served = result.get("returned_model")
            if expected and served and not str(served).startswith(expected):
                raise PinError(f"{generator_key}: expected model {expected}, API served {served}")
            if not (result.get("text") or "").strip():
                error = "empty response"
            elif result.get("finish_reason") not in NORMAL_FINISH:
                error = f"finish_reason={result.get('finish_reason')}"
        except StopGenerator:
            raise
        except Exception as exc:  # any SDK, network, quota or auth error
            message = _mask_secrets(f"{type(exc).__name__}: {exc}")
            if is_daily_quota_error(exc):
                raise QuotaExhausted(f"{generator_key}: daily quota used up: {message[:300]}") from None
            if is_access_error(exc):
                raise AccessDenied(f"{generator_key}: no access: {message[:300]}") from None
            error = message[:500]
        attempts.append({
            "attempt": n,
            "started_utc": started,
            "latency_s": round(time.monotonic() - t0, 2),
            "error": error,
            "finish_reason": result.get("finish_reason") if result else None,
            "returned_model": result.get("returned_model") if result else None,
            "usage": result.get("usage") if result else None,
            # The answer of a failed attempt is kept for inspection.
            "text": result.get("text") if (result and error) else None,
        })
        if error is None:
            final = result
            break
        if n < max_attempts:
            sleep(backoff[min(n - 1, len(backoff) - 1)])

    ok = final is not None
    return {
        "sample_id": sample_id(item["prompt_id"], condition, generator_key, replicate),
        "prompt_id": item["prompt_id"],
        "source": item.get("source"),
        "source_id": item.get("source_id"),
        "task_type": item.get("task_type"),
        "condition": condition,
        "label": condition,
        "replicate": replicate,
        "prompt_text": prompt_text,
        "messages": messages,
        "generator": generator_key,
        "provider": generator["provider"],
        # Azure: the deployment name from .env; other providers: the model id.
        "requested_model": generator.get("model")
        or os.environ.get(generator.get("deployment_env") or "", "").strip() or None,
        "returned_model": final.get("returned_model") if ok else None,
        "params": generator.get("params"),
        "status": "ok" if ok else "error",
        "response": final.get("text") if ok else None,
        "finish_reason": final.get("finish_reason") if ok else None,
        "usage": final.get("usage") if ok else None,
        "provider_meta": final.get("provider_meta") if ok else None,
        "checks": text_checks(final.get("text")) if ok else None,
        "attempts": attempts,
        "settings_hash": shash,
        "sdk": {SDK_PACKAGES.get(generator["provider"]): sdk_version(generator["provider"])},
        "run": run_info,
        "created_utc": utc_now(),
    }


def latest_records(path: Path) -> dict[str, dict]:
    """Last record per sample_id (records are appended, so later ones win)."""
    if not path.exists():
        return {}
    return {row["sample_id"]: row for row in read_jsonl(path)}


def validate_inputs(items: list[dict]) -> None:
    seen = set()
    for i, item in enumerate(items):
        for key in ("prompt_id", "prompt_en", "prompt_he"):
            if not str(item.get(key) or "").strip():
                raise SystemExit(f"input row {i}: missing {key}")
        if item["prompt_id"] in seen:
            raise SystemExit(f"duplicate prompt_id: {item['prompt_id']}")
        seen.add(item["prompt_id"])


def run(
    inputs: Path,
    run_name: str,
    generators: list[str] | None = None,
    config: dict | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    limit: int | None = None,
    dry_run: bool = False,
    workers: int | None = None,
    callers: dict[str, CallModel] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    conditions: tuple[str, ...] = CONDITIONS,
) -> dict[str, dict]:
    config = config or load_config()
    unknown = set(conditions) - set(CONDITIONS) - set(ABLATION_CONDITIONS)
    if unknown:
        raise SystemExit(f"unknown condition(s): {', '.join(sorted(unknown))}")
    items = read_jsonl(inputs)
    validate_inputs(items)
    if limit:
        items = items[:limit]
    keys = generators or [k for k, g in config["generators"].items() if g.get("enabled")]
    for key in keys:
        if key not in config["generators"]:
            raise SystemExit(f"unknown generator: {key}")

    out_dir = Path(output_root) / run_name
    summary: dict[str, dict] = {}
    for key in keys:
        generator = config["generators"][key]
        shash = settings_hash(generator, config)
        path = out_dir / f"{key}.jsonl"
        done = latest_records(path)
        other = {r["settings_hash"] for r in done.values()} - {shash}
        if other:
            raise SystemExit(
                f"{path} holds samples made with other settings ({', '.join(sorted(other))}); "
                "use a new --run-name"
            )
        jobs = [
            (item, condition, rep)
            for item in items
            for condition in conditions
            for rep in range(config["replicates"])
            if done.get(sample_id(item["prompt_id"], condition, key, rep), {}).get("status") != "ok"
        ]
        total = len(items) * len(conditions) * config["replicates"]
        print(f"[{key}] {total} samples, {total - len(jobs)} already ok, {len(jobs)} to generate")

        if dry_run:
            for item, condition, _ in jobs[:4]:
                print(f"  {item['prompt_id']} {condition}: {build_prompt(item, condition, config['template'])}")
            summary[key] = {"to_generate": len(jobs)}
            continue
        if not jobs:
            summary[key] = {"ok": total, "error": 0}
            continue

        call = (callers or {}).get(key) or build_caller(generator)
        run_info = {"run_name": run_name, "settings_hash": shash, "code": code_version(),
                    "python": platform.python_version(), "inputs": str(inputs),
                    "inputs_sha256": sha256_text(Path(inputs).read_text(encoding="utf-8"))}
        out_dir.mkdir(parents=True, exist_ok=True)
        write_lock = threading.Lock()
        throttle = Throttle(generator.get("min_interval_seconds", 0))
        counts = {"ok": 0, "error": 0}
        n_workers = workers or generator.get("max_workers", 1)
        stop = threading.Event()
        reasons: list[str] = []

        def job(item: dict, condition: str, rep: int) -> dict | None:
            if stop.is_set():
                return None  # an earlier fatal error stopped this generator
            try:
                return generate_one(item, condition, rep, key, generator, call,
                                    config, shash, run_info, throttle, sleep)
            except StopGenerator as exc:
                stop.set()
                reasons.append(str(exc))
                return None

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(job, *j) for j in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                record = future.result()
                if record is None:
                    continue
                with write_lock:
                    append_jsonl(path, record)
                counts[record["status"]] += 1
                if record["status"] == "error":
                    print(f"  error {record['sample_id']}: {record['attempts'][-1]['error']}")
                if i % 10 == 0 or i == len(jobs):
                    print(f"  [{key}] {i}/{len(jobs)} done ({counts['error']} errors)")
        if reasons:
            # Samples not saved stay missing and are generated on the next run.
            print(f"  [{key}] stopped: {reasons[0]}")
            counts["stopped"] = reasons[0][:300]
        summary[key] = counts
    return summary


def build_inputs(sample: Path, translations: Path, output: Path) -> list[dict]:
    """Join the English sample with the Hebrew translations from b3."""
    by_id = {row["prompt_id"]: row for row in read_jsonl(translations)}
    rows, skipped = [], []
    for s in read_jsonl(sample):
        t = by_id.get(s["prompt_id"])
        if not t or t.get("status") != "ok" or not (t.get("translation_he") or "").strip():
            skipped.append(s["prompt_id"])
            continue
        rows.append({
            "prompt_id": s["prompt_id"],
            "source": s.get("source"),
            "source_id": s.get("source_id"),
            "category": s.get("category"),
            "task_type": s.get("task_type"),
            "prompt_en": s["source_prompt_en"],
            "prompt_he": t["translation_he"].strip(),
            "translation": {
                "file": str(translations),
                "settings_hash": t.get("settings_hash"),
                "model_key": (t.get("settings") or {}).get("model_key"),
            },
        })
    write_jsonl(output, rows)
    print(f"{len(rows)} prompts written to {output}; {len(skipped)} skipped (no ok translation)")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-inputs", help="join the English sample with b3 translations")
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--translations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)

    p = sub.add_parser("run", help="generate answers")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--generators", help="comma-separated keys (default: enabled ones)")
    p.add_argument("--config", type=Path, default=CONFIG_PATH)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--limit", type=int, help="use only the first N prompts")
    p.add_argument("--workers", type=int, help="override max_workers")
    p.add_argument("--dry-run", action="store_true", help="build prompts, call nothing")
    p.add_argument("--template", help="prompt template file (default: the one in the config)")
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="comma-separated conditions (default: the two main ones; "
                        "ablation: he_prompt_no_lang)")

    args = parser.parse_args(argv)
    if args.command == "build-inputs":
        build_inputs(args.sample, args.translations, args.output)
        return 0

    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    summary = run(
        inputs=args.inputs,
        run_name=args.run_name,
        generators=args.generators.split(",") if args.generators else None,
        config=load_config(args.config, args.template),
        output_root=args.output_root,
        limit=args.limit,
        dry_run=args.dry_run,
        workers=args.workers,
        conditions=tuple(c.strip() for c in args.conditions.split(",") if c.strip()),
    )
    print(json.dumps(summary))
    return 1 if any(s.get("error") or s.get("stopped") for s in summary.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
