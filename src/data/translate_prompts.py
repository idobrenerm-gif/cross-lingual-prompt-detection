"""Translate the sampled pilot prompts into Hebrew (task b3).

Needs a running llama.cpp server with one of the models in
configs/translation.yaml. notebooks/02_translate_prompts_gpu.ipynb builds
and starts it on a Kaggle or Colab GPU.

Usage (from the repo root):
    python -m src.data.translate_prompts translate --model 24b --group trial \
        --output data/samples/b3_trial_24b.jsonl
    python -m src.data.translate_prompts translate --model 24b \
        --output data/processed/b3_translations.jsonl
    python -m src.data.translate_prompts review-sheet --group check_1 \
        --translations data/processed/b3_translations.jsonl \
        --output data/samples/b3_review_check_1.csv

The output file is saved after every prompt. Running the same command again
keeps the successful translations and retries only missing or failed ones. A
file made with other settings is never mixed or overwritten.

The automatic checks only mark translations for attention. They never change
or drop one, and they do not replace the hand check.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from src.data.translation_sample import SAMPLE_PATH, load_config, read_jsonl, write_jsonl

HEBREW = re.compile(r"[א-ת]")
NIKUD = re.compile(r"[֑-ׇֽֿׁׂׅׄ]")
LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z'’.-]*")
# Cyrillic, Arabic, Japanese kana and Chinese characters.
OTHER_SCRIPT = re.compile(r"[Ѐ-ӿ؀-ۿ぀-ヿ一-鿿]")
WRAPPER = re.compile(r"</?source>|</?think>|^\s*(התרגום|תרגום)\b[^\n]{0,20}:", re.IGNORECASE)

REVIEW_FIELDS = [
    "prompt_id", "task_type", "source_prompt_en", "translation_he",
    "verdict", "issue_type", "comment",
]

# Takes (messages, sampling settings) and returns content, reasoning,
# finish_reason, completion_tokens and server_model.
CallModel = Callable[[list[dict], dict], dict]


def strip_reasoning(text: str) -> str:
    """Drop a thinking block that the server left inside the answer."""
    return text.rsplit("</think>", 1)[-1].strip()


def run_settings(config: dict, model_key: str) -> dict:
    """Everything that can change a translation, saved with every record."""
    return {
        "model_key": model_key,
        "model": config["models"][model_key],
        "runtime": config["runtime"],
        "sampling": config["sampling"],
        "max_attempts": config["max_attempts"],
        "system_prompt": config["system_prompt"],
        "examples": config["examples"],
        "user_template": config["user_template"],
    }


def settings_hash(settings: dict) -> str:
    text = json.dumps(settings, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_messages(settings: dict, prompt: str) -> list[dict]:
    def user_turn(text: str) -> dict:
        # replace() and not format(): prompts may contain curly braces.
        content = settings["user_template"].strip().replace("{prompt}", text)
        return {"role": "user", "content": content}

    messages = [{"role": "system", "content": settings["system_prompt"].strip()}]
    for example in settings["examples"]:
        messages += [user_turn(example["en"]), {"role": "assistant", "content": example["he"]}]
    return [*messages, user_turn(prompt)]


def check_translation(source: str, translation: str) -> dict:
    """Automatic warnings. Each one can be a false alarm."""
    hebrew_letters = len(HEBREW.findall(translation))
    latin_words = LATIN_WORD.findall(translation)
    latin_letters = sum(c.isascii() and c.isalpha() for c in translation)
    length_ratio = len(translation) / max(len(source), 1)
    missing_numbers = Counter(re.findall(r"\d+", source)) - Counter(
        re.findall(r"\d+", translation)
    )
    flags = {
        "no_hebrew": hebrew_letters == 0,
        "mostly_latin": latin_letters > hebrew_letters,
        "latin_text": bool(latin_words),
        "other_script": bool(OTHER_SCRIPT.search(translation)),
        "nikud": bool(NIKUD.search(translation)),
        "wrapper_text": bool(WRAPPER.search(translation)),
        # A much longer text or new line breaks can mean that the model
        # answered the prompt instead of translating it.
        "too_long": length_ratio > 1.5 and len(translation) - len(source) > 20,
        "too_short": length_ratio < 0.4,
        "added_line_breaks": "\n" in translation and "\n" not in source,
        "question_mark_changed": ("?" in source) != ("?" in translation),
        "missing_number": bool(missing_numbers),
    }
    return {
        "latin_words": latin_words,
        "length_ratio": round(length_ratio, 2),
        "flags": [name for name, raised in flags.items() if raised],
    }


def translate_one(prompt: dict, settings: dict, call_model: CallModel) -> dict:
    """Translate one prompt. Failures are recorded, never raised."""
    messages = build_messages(settings, prompt["source_prompt_en"])
    record = {
        **prompt,
        "translation_he": None,
        "status": "error",
        "messages": messages,
        "settings": settings,
        "settings_hash": settings_hash(settings),
        "response": None,
        "checks": None,
        "attempts": [],
    }
    for attempt in range(settings["max_attempts"]):
        sampling = {**settings["sampling"], "seed": settings["sampling"]["seed"] + attempt}
        response, error, translation = None, None, ""
        try:
            response = call_model(messages, sampling)
            translation = strip_reasoning(response["content"] or "")
            if response["finish_reason"] != "stop":
                error = f"finish_reason={response['finish_reason']}"
            elif not translation:
                error = "empty translation"
        except Exception as exc:  # server, network or timeout error
            error = f"{type(exc).__name__}: {exc}"[:300]

        record["attempts"].append({
            "seed": sampling["seed"],
            "error": error,
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        record["response"] = response
        if error is None:
            record["translation_he"] = translation
            record["status"] = "ok"
            record["checks"] = check_translation(prompt["source_prompt_en"], translation)
            break
    return record


def translate_all(
    prompts: list[dict], settings: dict, call_model: CallModel, output: Path
) -> list[dict]:
    """Translate the prompts, keeping successful records already in output."""
    done: dict[str, dict] = {}
    if output.exists():
        expected = settings_hash(settings)
        by_id = {p["prompt_id"]: p for p in prompts}
        for record in read_jsonl(output):
            source = by_id.get(record["prompt_id"])
            if record["settings_hash"] != expected:
                raise ValueError(f"{output} was made with other settings; use a new file")
            if source is None or source["source_prompt_en"] != record["source_prompt_en"]:
                raise ValueError(f"{output} was made from other prompts; use a new file")
            done[record["prompt_id"]] = record

    for number, prompt in enumerate(prompts, start=1):
        prompt_id = prompt["prompt_id"]
        if done.get(prompt_id, {}).get("status") == "ok":
            continue
        record = translate_one(prompt, settings, call_model)
        done[prompt_id] = record
        write_jsonl([done[p["prompt_id"]] for p in prompts if p["prompt_id"] in done], output)
        flags = ", ".join(record["checks"]["flags"]) if record["checks"] else ""
        print(f"[{number}/{len(prompts)}] {prompt_id}: {record['status']} {flags}", flush=True)
    return [done[p["prompt_id"]] for p in prompts]


def select_group(prompts: list[dict], group: str) -> list[dict]:
    if group == "all":
        return prompts
    selected = [p for p in prompts if p["review_group"] == group]
    if not selected:
        raise ValueError(f"no prompts in review group {group!r}")
    return selected


def write_review_sheet(records: list[dict], group: str, output: Path) -> int:
    """Write an empty hand-check sheet for one review group.

    The automatic flags are left out on purpose, so they do not steer the
    reviewer. An existing sheet is never overwritten.
    """
    selected = select_group(records, group)
    failed = [r["prompt_id"] for r in selected if r["status"] != "ok"]
    if failed:
        raise ValueError(f"translate these prompts first: {', '.join(failed)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig, so Excel shows the Hebrew text correctly.
    with output.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, REVIEW_FIELDS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    return len(selected)


def make_server_caller(base_url: str) -> CallModel:
    from openai import OpenAI

    # max_retries=0: retries happen in translate_one, where they are logged.
    client = OpenAI(
        base_url=base_url, api_key="local-server-no-key", timeout=900, max_retries=0
    )

    def call(messages: list[dict], sampling: dict) -> dict:
        reply = client.chat.completions.create(
            model="local",
            messages=messages,
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            max_tokens=sampling["max_tokens"],
            seed=sampling["seed"],
            extra_body={"top_k": sampling["top_k"], "min_p": sampling["min_p"]},
        )
        choice = reply.choices[0]
        return {
            "content": choice.message.content,
            "reasoning": getattr(choice.message, "reasoning_content", None),
            "finish_reason": choice.finish_reason,
            "completion_tokens": reply.usage.completion_tokens if reply.usage else None,
            "server_model": reply.model,
        }

    return call


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description="Translate the b3 pilot prompts.")
    commands = parser.add_subparsers(dest="command", required=True)

    translate = commands.add_parser("translate")
    translate.add_argument("--model", required=True, choices=sorted(config["models"]))
    translate.add_argument("--group", default="all", choices=["all", "trial"])
    translate.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    translate.add_argument("--output", required=True, type=Path)

    review = commands.add_parser("review-sheet")
    review.add_argument("--group", required=True, choices=["check_1", "check_2"])
    review.add_argument("--translations", required=True, type=Path)
    review.add_argument("--output", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.command == "review-sheet":
        count = write_review_sheet(read_jsonl(args.translations), args.group, args.output)
        print(f"{count} translations to review: {args.output}")
        return 0

    prompts = select_group(read_jsonl(SAMPLE_PATH), args.group)
    settings = run_settings(config, args.model)
    records = translate_all(prompts, settings, make_server_caller(args.base_url), args.output)

    failed = [r["prompt_id"] for r in records if r["status"] != "ok"]
    flags = Counter(f for r in records if r["checks"] for f in r["checks"]["flags"])
    print(f"Translated {len(records) - len(failed)} of {len(records)}: {args.output}")
    print(f"Automatic flags: {dict(flags.most_common()) or 'none'}")
    if failed:
        print(f"Failed (run the same command again): {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
