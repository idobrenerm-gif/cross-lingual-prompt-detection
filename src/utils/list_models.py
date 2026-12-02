"""List the model ids offered by the OpenAI-compatible providers in the config.

Usage: python -m src.utils.list_models [--filter qwen,llama]
Prints ids only; never prints keys.
"""
from __future__ import annotations

import argparse
import os

import yaml
from dotenv import load_dotenv
from openai import OpenAI

from src.data.generate import CONFIG_PATH


def cloudflare_text_models(base_url: str, api_key: str) -> list[str]:
    """Cloudflare has no /models endpoint; use its model search API instead."""
    import httpx

    account_url = base_url.split("/ai/")[0]
    names, page = [], 1
    while True:
        resp = httpx.get(f"{account_url}/ai/models/search",
                         params={"task": "Text Generation", "per_page": 100, "page": page},
                         headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
        resp.raise_for_status()
        batch = resp.json().get("result", [])
        names += [m["name"] for m in batch]
        if len(batch) < 100:
            return sorted(names)
        page += 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", default="", help="comma-separated substrings to keep (case-insensitive)")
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
        client = OpenAI(base_url=os.path.expandvars(gen["base_url"]), api_key=api_key, max_retries=0, timeout=30)
        try:
            if "api.cloudflare.com" in gen["base_url"]:
                ids = cloudflare_text_models(os.path.expandvars(gen["base_url"]), api_key)
            else:
                ids = sorted(m.id for m in client.models.list().data)
        except Exception as exc:  # some providers (e.g. Cloudflare) have no /models endpoint
            print(f"{gen['base_url']}: cannot list models ({type(exc).__name__}: {str(exc)[:80]})")
            continue
        wanted = [f.strip().lower() for f in args.filter.split(",") if f.strip()]
        ids = [i for i in ids if not wanted or any(w in i.lower() for w in wanted)]
        print(f"{gen['base_url']}:")
        for i in ids:
            print(f"  {i}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
