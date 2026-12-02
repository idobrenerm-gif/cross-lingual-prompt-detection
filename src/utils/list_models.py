"""List the model ids offered by the OpenAI-compatible providers in the config.

Usage: python -m src.utils.list_models [--filter qwen]
Prints ids only; never prints keys.
"""
from __future__ import annotations

import argparse
import os

import yaml
from dotenv import load_dotenv
from openai import OpenAI

from src.data.generate import CONFIG_PATH


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", default="", help="substring to keep (case-insensitive)")
    args = parser.parse_args()
    load_dotenv()
    config = yaml.safe_load(CONFIG_PATH.read_text())
    seen = set()
    for key, gen in config["generators"].items():
        if gen.get("provider") != "openai_compatible" or gen["base_url"] in seen:
            continue
        seen.add(gen["base_url"])
        api_key = os.environ.get(gen["api_key_env"], "").strip()
        if not api_key:
            print(f"{key}: {gen['api_key_env']} is not set, skipped")
            continue
        client = OpenAI(base_url=gen["base_url"], api_key=api_key, max_retries=0, timeout=30)
        ids = sorted(m.id for m in client.models.list().data)
        ids = [i for i in ids if args.filter.lower() in i.lower()]
        print(f"{gen['base_url']}:")
        for i in ids:
            print(f"  {i}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
