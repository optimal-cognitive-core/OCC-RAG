from __future__ import annotations

import io
import json
from collections.abc import Iterator
from threading import Event
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from mmar_retriever import corpus_service
from mmar_retriever.generation_stream import StreamUpdate
from mmar_retriever.occ import GenerationCancelled
from mmar_retriever.occ_model import OCCAnswerer


class FakeHTTP:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.prompt_tokens = 20
        self.error = False
        self.events: list[dict[str, Any]] = [
            {"content": "<think>Check the date.", "timings": {"predicted_n": 6}},
            {"content": "</thi", "timings": {"predicted_n": 7}},
            {"content": "nk>", "timings": {"predicted_n": 8}},
            {
                "content": '{"status":"ANSWERABLE","answer":"1994","sources":[2]}',
                "stop": True,
                "timings": {"predicted_n": 28},
            },
        ]

    def open(self, request: Request, *, timeout: float) -> io.BytesIO:
        assert isinstance(request.data, bytes)
        payload = json.loads(request.data)
        self.requests.append((request.selector, payload))
        if request.selector == "/apply-template":
            return io.BytesIO(json.dumps({"prompt": "rendered OCC template"}).encode())
        if request.selector == "/tokenize":
            assert payload["content"] == "rendered OCC template"
            return io.BytesIO(json.dumps({"tokens": [1] * self.prompt_tokens}).encode())
        assert request.selector == "/completion"
        if self.error:
            raise HTTPError(request.full_url, 400, "bad request", {}, io.BytesIO(b"context error"))  # type: ignore[arg-type]
        return io.BytesIO(
            b"".join(
                b"data: " + json.dumps(event).encode() + b"\n\n"
                for event in self.events
            )
        )


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[OCCAnswerer, FakeHTTP]]:
    model = OCCAnswerer(max_new_tokens=100, context_size=256)
    model._base = "http://127.0.0.1:12345"
    http = FakeHTTP()
    monkeypatch.setattr(model, "_http", http)
    monkeypatch.setattr(model, "_ensure_server", lambda cancel: model._check(cancel))
    # Publish every event without wall-clock sleeps.
    ticks = iter(i * 0.2 for i in range(100))
    monkeypatch.setattr("mmar_retriever.occ_model.perf_counter", lambda: next(ticks))
    try:
        yield model, http
    finally:
        model.close()


def test_template_stream_metrics_and_optional_full_answer(
    backend: tuple[OCCAnswerer, FakeHTTP],
) -> None:
    model, http = backend
    documents = [{"text": "Founded in 1987."}, {"text": "Opened in 1994."}]
    phases: list[str] = []
    updates: list[StreamUpdate] = []
    answer = model.answer(
        "When did it open?", documents, progress=phases.append, on_stream=updates.append
    )
    assert http.requests[0] == (
        "/apply-template",
        {
            "messages": [{"role": "user", "content": "When did it open?"}],
            "chat_template_kwargs": {"documents": documents},
            "add_generation_prompt": True,
        },
    )
    payload = http.requests[-1][1]
    assert payload["prompt"] == "rendered OCC template"
    assert payload["temperature"] == 0 and payload["n_predict"] == 100
    assert phases == ["loading", "processing_context", "reasoning", "generating"]
    assert answer["answer"] == "1994" and answer["sources"] == [2]
    assert answer["full_answer"] == ""
    assert answer["reasoning"] == "Check the date."
    assert updates[1]["reasoning"] == "Check the date."
    assert answer["metrics"]["answer_tokens"] == 28  # All tokens, not SSE event count.
    assert answer["metrics"]["tokens_per_second"] > 0


def test_context_is_rejected_before_generation(
    backend: tuple[OCCAnswerer, FakeHTTP],
) -> None:
    model, http = backend
    http.prompt_tokens = 200
    with pytest.raises(ValueError, match="context-size"):
        model.answer("question", [{"text": "document"}])
    assert not any(route == "/completion" for route, _ in http.requests)


def test_cancel_at_stream_callback_stops_process(
    backend: tuple[OCCAnswerer, FakeHTTP], monkeypatch: pytest.MonkeyPatch
) -> None:
    model, _ = backend
    cancel = Event()
    stopped = Event()
    monkeypatch.setattr(model, "_stop_process", stopped.set)
    with pytest.raises(GenerationCancelled):
        model.answer(
            "question",
            [{"text": "document"}],
            cancel=cancel,
            on_stream=lambda update: cancel.set(),
        )
    assert stopped.is_set()


def test_already_cancelled_does_not_load(
    backend: tuple[OCCAnswerer, FakeHTTP],
) -> None:
    model, http = backend
    cancel = Event()
    cancel.set()
    with pytest.raises(GenerationCancelled):
        model.answer("question", [], cancel=cancel)
    assert http.requests == []


@pytest.mark.parametrize(
    "mode", ["disconnect", "invalid_json", "bad_source", "truncated", "http_error"]
)
def test_errors_are_not_presented_as_answers(
    backend: tuple[OCCAnswerer, FakeHTTP], mode: str
) -> None:
    model, http = backend
    if mode == "disconnect":
        http.events = http.events[:2]
    elif mode == "invalid_json":
        http.events[-1]["content"] = '{"status":'
    elif mode == "bad_source":
        http.events[-1][
            "content"
        ] = '{"status":"ANSWERABLE","answer":"yes","sources":[3]}'
    elif mode == "truncated":
        http.events[-1]["truncated"] = True
    else:
        http.error = True
    with pytest.raises((ValueError, RuntimeError)):
        model.answer("question", [{"text": "document"}, {"text": "another"}])


def test_service_launcher_uses_model_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = OCCAnswerer()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(corpus_service, "OCCAnswerer", lambda *args, **kwargs: model)
    monkeypatch.setattr(
        corpus_service, "create_corpus_server", lambda **kwargs: captured.update(kwargs)
    )
    monkeypatch.setattr(corpus_service, "_serve", lambda *args: None)
    corpus_service.serve_corpus_app()
    assert captured["answerer"] is model
    assert model._closed.is_set()


def test_start_failure_still_closes_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    model = OCCAnswerer()
    monkeypatch.setattr(corpus_service, "OCCAnswerer", lambda *args, **kwargs: model)

    def fail(**kwargs: Any) -> None:
        raise OSError("port in use")

    monkeypatch.setattr(corpus_service, "create_corpus_server", fail)
    with pytest.raises(OSError):
        corpus_service.serve_corpus_app()
    assert model._closed.is_set()
