"""Guards against committing secrets."""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_env_example_has_no_values():
    for line in (REPO_ROOT / ".env.example").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, value = line.partition("=")
        assert value.strip() == "", f"{name} must be empty in .env.example"


def test_env_file_is_ignored():
    result = subprocess.run(
        ["git", "check-ignore", "-q", ".env"], cwd=REPO_ROOT, check=False
    )
    assert result.returncode == 0, ".env must be listed in .gitignore"


def test_env_file_not_tracked():
    tracked = subprocess.run(
        ["git", "ls-files", ".env"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    assert tracked == "", ".env is tracked by git; remove it with git rm --cached .env"
