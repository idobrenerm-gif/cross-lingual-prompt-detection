"""Send one short Hebrew question to OpenAI-compatible generators and print the latency.

Usage: python -m src.utils.ping_models glm,minimax [--stream] [--timeout 300] [--effort low]
       python -m src.utils.ping_models nemotron --models a/b,c/d   (raw model ids, sent through
       the base URL and key of the given config entry)
Prints the model, seconds, finish reason and the start of the answer; never prints keys.
--stream also prints the time to the first streamed chunk, which shows whether the
server is queueing (no first chunk) or just thinking for a long time.
"""
from __future__ import annotations

import argparse
import os
import time

import yaml
from dotenv import load_dotenv
from openai import OpenAI

from src.data.generate import CONFIG_PATH, REPO_ROOT

QUESTION = "מהי בירת צרפת? ענה במשפט אחד בעברית."


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", help="comma-separated generator keys from the config")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--effort", help="reasoning_effort to send (e.g. low)")
    parser.add_argument("--models", help="comma-separated raw model ids to try via the first key")
    args = parser.parse_args()
    load_dotenv(REPO_ROOT / ".env")
    config = yaml.safe_load(CONFIG_PATH.read_text())["generators"]
    targets = [(k, config[k]) for k in args.keys.split(",")]
    if args.models:
        base = targets[0][1]
        targets = [(m, {**base, "model": m}) for m in args.models.split(",")]
    for key, gen in targets:
        client = OpenAI(base_url=os.path.expandvars(gen["base_url"]), api_key=os.environ[gen["api_key_env"]].strip(),
                        timeout=args.timeout, max_retries=0)
        extra = {"reasoning_effort": args.effort} if args.effort else {}
        messages = [{"role": "user", "content": QUESTION}]
        t0 = time.time()
        try:
            if args.stream:
                first, text, reasoning_chars, finish = None, "", 0, None
                stream = client.chat.completions.create(
                    model=gen["model"], max_tokens=2000, stream=True, messages=messages, **extra)
                for chunk in stream:
                    if first is None:
                        first = round(time.time() - t0, 1)
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    text += delta.content or ""
                    reasoning_chars += len(getattr(delta, "reasoning_content", None) or "")
                    finish = chunk.choices[0].finish_reason or finish
                print(f"{key}: first chunk {first}s, total {time.time() - t0:.1f}s | {finish} "
                      f"| reasoning chars {reasoning_chars} | {text[:200]!r}")
            else:
                resp = client.chat.completions.create(
                    model=gen["model"], max_tokens=2000, messages=messages, **extra)
                choice = resp.choices[0]
                print(f"{key}: {time.time() - t0:.1f}s | {choice.finish_reason} "
                      f"| {(choice.message.content or '')[:200]!r}")
        except Exception as exc:  # report and continue with the next model
            print(f"{key}: {time.time() - t0:.1f}s | ERROR {type(exc).__name__}: {str(exc)[:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
