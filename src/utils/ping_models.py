"""Send one short Hebrew question to each OpenAI-compatible generator and print the latency.

Usage: python -m src.utils.ping_models glm,minimax
Prints the model, seconds, finish reason and the start of the answer; never prints keys.
"""
from __future__ import annotations

import os
import sys
import time

import yaml
from dotenv import load_dotenv
from openai import OpenAI

from src.data.generate import CONFIG_PATH, REPO_ROOT

QUESTION = "מהי בירת צרפת? ענה במשפט אחד בעברית."


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    keys = sys.argv[1].split(",") if len(sys.argv) > 1 else []
    config = yaml.safe_load(CONFIG_PATH.read_text())["generators"]
    for key in keys:
        gen = config[key]
        client = OpenAI(base_url=gen["base_url"], api_key=os.environ[gen["api_key_env"]].strip(),
                        timeout=120, max_retries=0)
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=gen["model"], max_tokens=2000, messages=[{"role": "user", "content": QUESTION}])
            choice = resp.choices[0]
            print(f"{key}: {time.time() - t0:.1f}s | {choice.finish_reason} | {(choice.message.content or '')[:200]!r}")
        except Exception as exc:  # report and continue with the next model
            print(f"{key}: {time.time() - t0:.1f}s | ERROR {str(exc)[:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
