"""Check that the API keys in .env work, without printing them.

Usage (from the repo root):
    python -m src.utils.check_api_keys

For each provider:
- SKIPPED if its variables are empty in .env
- OK if one cheap authenticated call succeeds
- FAIL with the error type and message otherwise

Calls made:
- Anthropic, Gemini: list available models (no tokens billed).
- Azure OpenAI: one tiny chat completion against your deployment
  (a few tokens), because that also checks the deployment name.

Exit code is 1 if any configured provider fails, else 0.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable

from dotenv import load_dotenv


@dataclass
class Result:
    provider: str
    status: str  # "OK" | "SKIPPED" | "FAIL"
    detail: str = ""


def _missing(names: list[str]) -> list[str]:
    return [n for n in names if not os.getenv(n, "").strip()]


def _mask_secrets(text: str) -> str:
    """Remove any configured secret value from an error message."""
    for name in ("AZURE_OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        value = os.getenv(name, "").strip()
        if len(value) >= 8:  # skip placeholders too short to be real keys
            text = text.replace(value, "***")
    return text


def check_azure_openai() -> str:
    from openai import OpenAI

    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].strip().rstrip("/")
    client = OpenAI(
        base_url=f"{endpoint}/openai/v1/",
        api_key=os.environ["AZURE_OPENAI_API_KEY"].strip(),
    )
    deployment = os.environ["AZURE_OPENAI_DEPLOYMENT"].strip()
    resp = client.chat.completions.create(
        model=deployment,
        messages=[{"role": "user", "content": "Reply with the word OK."}],
        max_completion_tokens=16,
    )
    return f"deployment '{deployment}' answered (model: {resp.model})"


def check_gemini() -> str:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    names = [m.name for m in client.models.list()]
    return f"{len(names)} models visible"


def check_anthropic() -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"].strip())
    names = [m.id for m in client.models.list()]
    return f"{len(names)} models visible"


CHECKS: list[tuple[str, list[str], Callable[[], str]]] = [
    (
        "Azure OpenAI",
        ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"],
        check_azure_openai,
    ),
    ("Google Gemini", ["GEMINI_API_KEY"], check_gemini),
    ("Anthropic", ["ANTHROPIC_API_KEY"], check_anthropic),
]


def run_checks() -> list[Result]:
    results = []
    for provider, env_vars, check in CHECKS:
        missing = _missing(env_vars)
        if len(missing) == len(env_vars):
            results.append(Result(provider, "SKIPPED", "no values in .env"))
            continue
        if missing:
            results.append(Result(provider, "FAIL", f"missing: {', '.join(missing)}"))
            continue
        try:
            results.append(Result(provider, "OK", check()))
        except Exception as exc:  # report any SDK / network / auth error
            msg = _mask_secrets(f"{type(exc).__name__}: {exc}")
            results.append(Result(provider, "FAIL", msg[:300]))
    return results


def main() -> int:
    load_dotenv()
    results = run_checks()
    width = max(len(r.provider) for r in results)
    for r in results:
        print(f"{r.provider:<{width}}  {r.status:<7}  {r.detail}")
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
