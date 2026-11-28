"""Check prompt skipping, reasoning boundaries and measured generation output."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from mmar_retriever import generation_stream
from mmar_retriever.generation_stream import (
    GenerationStream,
    StreamUpdate,
    reasoning_text,
)


class Tokenizer:
    eos_token_id = 0

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return [ord(char) for char in text]

    def decode(self, tokens: list[int], **kwargs: Any) -> str:
        return "".join(chr(token) for token in tokens)


def tensor(tokens: list[int]) -> Any:
    return SimpleNamespace(tolist=lambda: tokens)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<thi", ""),
        ("<think>Проверяю факт", "Проверяю факт"),
        ("<think>Reason</thi", "Reason"),
        ('<think>Reason</think>{"answer":"answer"}', "Reason"),
        ('Reason</think>{"answer":"answer"}', "Reason"),
        ('{"answer":"No reasoning"}', ""),
    ],
)
def test_reasoning_boundaries(text: str, expected: str) -> None:
    assert reasoning_text(text) == expected


def test_stream_skips_prompt_and_counts_response_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [10.0]
    monkeypatch.setattr(generation_stream, "perf_counter", lambda: now[0])
    tokenizer = Tokenizer()
    updates: list[StreamUpdate] = []
    stream = GenerationStream(tokenizer, updates.append)
    stream.put(tensor(tokenizer.encode("PRIVATE PROMPT")))
    now[0] = 11.0
    reasoning = "<think>Reason</think>"
    stream.put(tensor(tokenizer.encode("<think>Reason")))
    assert updates[-1]["reasoning"] == "Reason"
    assert updates[-1]["metrics"]["answer_tokens"] == len("<think>Reason")
    now[0] = 12.0
    stream.put(tensor(tokenizer.encode('</think>{"answer":"Yes"}') + [0, 999]))
    stream.end()
    now[0] = 999.0
    result = stream.snapshot()
    count = len(reasoning + '{"answer":"Yes"}') + 1
    assert result["reasoning"] == "Reason"
    assert result["metrics"] == {
        "answer_tokens": count,
        "tokens_per_second": count / 2,
        "generation_seconds": 2.0,
    }
    assert "PRIVATE" not in str(result)


def test_no_reasoning_counts_all_response_tokens() -> None:
    stream = GenerationStream(Tokenizer())
    stream.put(tensor([123]))
    stream.put(tensor([ord(c) for c in '{"answer":"Yes"}']))
    stream.end()
    result = stream.snapshot()
    assert result["reasoning"] == ""
    assert result["metrics"]["answer_tokens"] == len('{"answer":"Yes"}')


@pytest.mark.parametrize(
    "parts, expected",
    [
        (
            ["<thi", "nk>Reason", "</thi", "nk>", '{"answer":"Yes"}'],
            ["reasoning", "reasoning", "reasoning", "generating", "generating"],
        ),
        (['{"answer":', '"Yes"}'], ["generating", "generating"]),
        (
            ["Reason", "</think>", '{"answer":"Yes"}'],
            ["reasoning", "generating", "generating"],
        ),
    ],
)
def test_stream_phase_transitions(parts: list[str], expected: list[str]) -> None:
    tokenizer = Tokenizer()
    phases: list[str] = []
    stream = GenerationStream(tokenizer, on_phase=phases.append)
    stream.put(tensor(tokenizer.encode("PROMPT")))
    assert phases == []
    for part, phase in zip(parts, expected, strict=True):
        stream.put(tensor(tokenizer.encode(part)))
        assert phases[-1] == phase
    stream.put(tensor([0]))
    stream.end()
    assert phases == list(dict.fromkeys(expected))
