"""Tests for c3 cleaning and splitting (no API calls)."""
from src.data import clean_split as cs


def _rows(pid, task="open_qa", no_hebrew=False, skip=None):
    return [{"prompt_id": pid, "task_type": task, "generator": g, "condition": c,
             "checks": {"no_hebrew": no_hebrew and g == "nemotron" and c == "he_prompt"}}
            for g in cs.GENERATORS for c in cs.CONDITIONS if (g, c) != skip]


def test_clean_drops_whole_prompt():
    rows = _rows("a") + _rows("b", no_hebrew=True) + _rows("c", skip=("nemotron", "en_suffix"))
    kept, dropped = cs.clean(rows)
    assert {r["prompt_id"] for r in kept} == {"a"} and len(kept) == 4
    assert dropped == {"b": "no_hebrew", "c": "missing_answer"}


def test_splits_are_stratified_and_deterministic():
    tasks = {f"{t}{i}": t for t in ("qa", "bs", "sw") for i in range(100)}
    s1 = cs.assign_splits(tasks, 0.2, 5, seed=1)
    assert s1 == cs.assign_splits(tasks, 0.2, 5, seed=1)
    for t in ("qa", "bs", "sw"):
        assert sum(s1[p][0] == "test" for p in tasks if tasks[p] == t) == 20
    assert {f for s, f in s1.values() if s == "train"} == {0, 1, 2, 3, 4}
