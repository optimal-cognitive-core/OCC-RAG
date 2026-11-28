"""Shared OCC answer types, cancellation, and validation of grounded answers."""

from __future__ import annotations

import json
from collections.abc import Callable
from threading import Event
from typing import Literal, NotRequired, Protocol, TypedDict

from mmar_retriever.generation_stream import (
    GenerationMetrics,
    StreamUpdate,
)


class GenerationCancelled(Exception):
    """The user stopped generation; an incomplete response is not an error."""


def check_cancelled(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise GenerationCancelled()


class Answer(TypedDict):
    status: Literal["ANSWERABLE", "UNANSWERABLE"]
    answer: str
    full_answer: str
    sources: list[int]
    reasoning: NotRequired[str]
    metrics: NotRequired[GenerationMetrics]


class Answerer(Protocol):
    def answer(
        self,
        question: str,
        documents: list[dict[str, str]],
        *,
        progress: Callable[[str], None] | None = None,
        on_stream: Callable[[StreamUpdate], None] | None = None,
        cancel: Event | None = None,
    ) -> Answer: ...


def parse_answer(completion: str, document_count: int) -> Answer:
    try:
        value = json.loads(completion.rsplit("</think>", 1)[-1].strip())
    except json.JSONDecodeError as error:
        raise ValueError(
            "OCC returned invalid or incomplete JSON. "
            "Try increasing --max-new-tokens if generation was cut off."
        ) from error
    if not isinstance(value, dict) or value.get("status") not in (
        "ANSWERABLE",
        "UNANSWERABLE",
    ):
        raise ValueError("OCC returned an invalid answer status.")
    full_answer = value.get("full_answer")
    if full_answer is None:
        full_answer = ""
    if not isinstance(value.get("answer"), str) or not isinstance(full_answer, str):
        raise ValueError("OCC output must contain answer and full_answer strings.")
    sources = value.get("sources")
    if not isinstance(sources, list) or any(
        type(source) is not int or not 1 <= source <= document_count
        for source in sources
    ):
        raise ValueError("OCC returned source IDs outside the retrieved context.")
    if value["status"] == "ANSWERABLE" and (not sources or not value["answer"].strip()):
        raise ValueError("An ANSWERABLE response must include an answer and sources.")
    return {
        "status": value["status"],
        "answer": value["answer"],
        "full_answer": full_answer,
        "sources": list(dict.fromkeys(sources)),
    }
