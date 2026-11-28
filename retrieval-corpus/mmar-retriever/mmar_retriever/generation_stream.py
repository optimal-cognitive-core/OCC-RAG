"""Collect generated tokens and publish OCC reasoning without changing decoding."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any, TypedDict


class GenerationMetrics(TypedDict):
    answer_tokens: int
    tokens_per_second: float
    generation_seconds: float


class StreamUpdate(TypedDict):
    reasoning: str
    metrics: GenerationMetrics


def reasoning_text(completion: str) -> str:
    before, closing, _ = completion.partition("</think>")
    if "<think>" in before:
        text = before.split("<think>", 1)[1]
    elif closing:
        text = before
    else:
        return ""
    # Hold incomplete closing tags until the remaining tokens arrive.
    if not closing:
        for length in range(len("</think>") - 1, 0, -1):
            if text.endswith("</think>"[:length]):
                text = text[:-length]
                break
    return text.strip()


class GenerationStream:
    def __init__(
        self,
        tokenizer: Any,
        on_stream: Callable[[StreamUpdate], None] | None = None,
        *,
        on_phase: Callable[[str], None] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.on_stream = on_stream
        self.on_phase = on_phase
        self._phase = "processing_context"
        self.tokens: list[int] = []
        self._prompt = True
        self._ended = False
        self._started = perf_counter()
        self._finished: float | None = None
        self._published = self._started
        self._generated = 0

    def put(self, value: Any) -> None:
        if self._prompt:
            self._prompt = False
            return
        if self._ended:
            return
        incoming = value.tolist()
        if incoming and isinstance(incoming[0], list):
            incoming = incoming[0]
        for token in incoming:
            self._generated += 1
            if token == self.tokenizer.eos_token_id:
                self._ended = True
                break
            self.tokens.append(token)
        if incoming and self.on_phase and self._phase != "generating":
            completion = self.tokenizer.decode(self.tokens, skip_special_tokens=False)
            phase = (
                "generating"
                if "</think>" in completion or completion.lstrip().startswith("{")
                else "reasoning"
            )
            if phase != self._phase:
                self._phase = phase
                self.on_phase(phase)
        now = perf_counter()
        if self.on_stream and now - self._published >= 0.1:
            self.on_stream(self.snapshot())
            self._published = now

    def end(self) -> None:
        self._finished = perf_counter()
        if self.on_stream:
            self.on_stream(self.snapshot())

    def snapshot(self) -> StreamUpdate:
        completion = self.tokenizer.decode(self.tokens, skip_special_tokens=False)
        finished = self._finished if self._finished is not None else perf_counter()
        elapsed = max(finished - self._started, 1e-9)
        return {
            "reasoning": reasoning_text(completion),
            "metrics": {
                "answer_tokens": self._generated,
                "tokens_per_second": round(self._generated / elapsed, 2),
                "generation_seconds": round(elapsed, 3),
            },
        }
