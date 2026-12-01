"""Tests for the prompt-source filters (no network)."""

from src.data.prompt_sources import (
    dedupe,
    drop_reason,
    rows_from_dolly,
    rows_from_no_robots,
)


def _nr(category, messages, prompt="What is the capital of France?"):
    return {"prompt_id": "x", "prompt": prompt, "category": category, "messages": messages}


USER = {"role": "user", "content": "q"}
ASSISTANT = {"role": "assistant", "content": "Paris."}
SYSTEM = {"role": "system", "content": "You are a pirate."}


def test_no_robots_kept_and_dropped():
    rows = rows_from_no_robots(
        [
            _nr("Open QA", [USER, ASSISTANT]),
            _nr("Chat", [USER, ASSISTANT]),
            _nr("Open QA", [SYSTEM, USER, ASSISTANT]),
            _nr("Brainstorm", [USER, ASSISTANT, USER, ASSISTANT]),
        ],
        split="train",
    )
    assert [drop_reason(r) for r in rows] == [None, "category", "multi_turn", "multi_turn"]
    assert rows[0].task_type == "open_qa"
    assert rows[0].reference_response == "Paris."


def test_dolly_context_and_lengths():
    base = {"instruction": "Name three fruits.", "context": "", "response": "Apple, pear, plum."}
    rows = rows_from_dolly(
        [
            {**base, "category": "brainstorming"},
            {**base, "category": "closed_qa"},
            {**base, "category": "general_qa", "context": "Some passage."},
            {**base, "category": "open_qa", "instruction": "a" * 301},
            {**base, "category": "creative_writing", "response": "b" * 501},
        ]
    )
    assert [drop_reason(r) for r in rows] == [
        None,
        "category",
        "has_context",
        "long_prompt",
        "long_reference",
    ]
    assert rows[0].task_type == "brainstorm"
    assert rows[4].task_type == "short_writing"


def test_dedupe_is_case_and_space_insensitive():
    base = {"context": "", "response": "r", "category": "open_qa"}
    rows = rows_from_dolly(
        [{**base, "instruction": "Who is X?"}, {**base, "instruction": "who  is x?"}]
    )
    assert len(dedupe(rows)) == 1


def test_review_flags():
    from src.data.prompt_sources import review_flags

    assert review_flags("Write a haiku about cats")["flag_language_specific"]
    assert review_flags("Write a 5-7-5 poem")["flag_language_specific"]
    assert review_flags("Label each of the following: Tom, Ann")["flag_embedded_text"]
    assert review_flags("Solve the equation y = 7x + 2")["flag_reasoning"]
    assert not any(review_flags("What is the capital of France?").values())
