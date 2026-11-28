"""Check asynchronous answers, source mapping and model failures through HTTP."""

from collections.abc import Callable
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError

import pytest
from service_helpers import request, running

from mmar_retriever.corpus_store import CorpusStore
from mmar_retriever.generation_stream import StreamUpdate
from mmar_retriever.occ import Answer, check_cancelled


class FakeOCC:
    def __init__(self) -> None:
        self.entered = Event()
        self.release = Event()
        self.release.set()
        self.calls: list[tuple[str, list[dict[str, str]]]] = []
        self.failure = False
        self.unanswerable = False
        self.sources = [1]

    def answer(
        self,
        question: str,
        documents: list[dict[str, str]],
        *,
        progress: Callable[[str], None] | None = None,
        on_stream: Callable[[StreamUpdate], None] | None = None,
        cancel: Event | None = None,
    ) -> Answer:
        self.calls.append((question, documents))
        if progress:
            progress("generating")
        if on_stream:
            on_stream(
                {
                    "reasoning": "Checking the archive date.",
                    "metrics": {
                        "answer_tokens": 8,
                        "tokens_per_second": 4.0,
                        "generation_seconds": 2.0,
                    },
                }
            )
        self.entered.set()
        import time

        deadline = time.monotonic() + 10
        while not self.release.wait(timeout=0.01):
            check_cancelled(cancel)
            assert time.monotonic() < deadline
        check_cancelled(cancel)
        if self.failure:
            raise ValueError("OCC returned invalid or incomplete JSON.")
        return {
            "status": "UNANSWERABLE" if self.unanswerable else "ANSWERABLE",
            "answer": "Not stated." if self.unanswerable else "1994",
            "full_answer": (
                "No date is given."
                if self.unanswerable
                else "The archive opened in 1994."
            ),
            "sources": [] if self.unanswerable else self.sources,
            "reasoning": "Checking the archive date.",
            "metrics": {
                "answer_tokens": 20,
                "tokens_per_second": 4.0,
                "generation_seconds": 5.0,
            },
        }


@pytest.fixture
def storage(tmp_path: Path) -> Path:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "archive.txt").write_text("The archive opened in 1994.")
    store = CorpusStore(tmp_path / "indexes")
    store.create("archive", str(documents), "en", background=False)
    return store.directory


def wait_answer(url: str, token: str, job: str) -> dict[str, Any]:
    import time

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = request(url, token, "/api/answer?id=" + job)
        assert isinstance(state, dict)
        if state["phase"] in ("ready", "error", "cancelled"):
            return state
        time.sleep(0.01)
    raise AssertionError("Answer did not finish")


def test_grounded_answer_and_no_hits(storage: Path) -> None:
    model = FakeOCC()
    with running(storage, model) as (url, token):
        corpus_id = request(url, token, "/api/corpora")["corpora"][0]["id"]
        job = request(
            url,
            token,
            "/api/answer",
            {"id": corpus_id, "question": "archive", "top_k": 3},
        )
        state = wait_answer(url, token, job["id"])
        result = state["result"]
        assert "hits" not in state
        assert result["status"] == "ANSWERABLE"
        assert result["sources"] == [1]
        assert result["answer"] == "1994"
        assert result["full_answer"] == "The archive opened in 1994."
        assert result["model_used"] is True
        assert result["documents"] == ["archive.txt"]
        assert "evidence" not in result
        assert result["reasoning"] == "Checking the archive date."
        assert result["metrics"]["answer_tokens"] == 20
        assert model.calls == [("archive", [{"text": "The archive opened in 1994."}])]
        job = request(
            url, token, "/api/answer", {"id": corpus_id, "question": "zzzznomatch"}
        )
        result = wait_answer(url, token, job["id"])["result"]
        assert result["status"] == "UNANSWERABLE" and not result["model_used"]
        assert result["documents"] == [] and len(model.calls) == 1


def test_busy_answer_does_not_block_corpus_requests(storage: Path) -> None:
    model = FakeOCC()
    model.release.clear()
    with running(storage, model) as (url, token):
        corpus_id = request(url, token, "/api/corpora")["corpora"][0]["id"]
        try:
            job = request(
                url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
            )
            assert model.entered.wait(timeout=5)
            assert (
                request(url, token, "/api/answer?id=" + job["id"])["phase"]
                == "generating"
            )
            state = request(url, token, "/api/answer?id=" + job["id"])
            assert state["reasoning"] == "Checking the archive date."
            assert state["metrics"]["answer_tokens"] == 8
            assert request(url, token, "/api/corpora")["corpora"][0]["searchable"]
            with pytest.raises(HTTPError) as error:
                request(
                    url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
                )
            assert error.value.code == 409
            with pytest.raises(HTTPError) as error:
                request(url, "wrong", "/api/answer?id=" + job["id"])
            assert error.value.code == 403
        finally:
            model.release.set()
        assert wait_answer(url, token, job["id"])["phase"] == "ready"


def test_model_unanswerable_and_error_are_distinct(storage: Path) -> None:
    model = FakeOCC()
    model.unanswerable = True
    with running(storage, model) as (url, token):
        corpus_id = request(url, token, "/api/corpora")["corpora"][0]["id"]
        job = request(
            url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
        )
        result = wait_answer(url, token, job["id"])["result"]
        assert result["status"] == "UNANSWERABLE" and result["model_used"]
        model.failure = True
        job = request(
            url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
        )
        state = wait_answer(url, token, job["id"])
        assert state["phase"] == "error" and "JSON" in state["error"]
        assert "result" not in state
        model.failure = False
        job = request(
            url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
        )
        assert wait_answer(url, token, job["id"])["phase"] == "ready"


@pytest.mark.parametrize(
    "data",
    [
        {"question": " "},
        {"question": "archive", "top_k": True},
    ],
)
def test_invalid_request(storage: Path, data: dict[str, Any]) -> None:
    with running(storage, FakeOCC()) as (url, token):
        corpus_id = request(url, token, "/api/corpora")["corpora"][0]["id"]
        with pytest.raises(HTTPError) as error:
            request(url, token, "/api/answer", {**data, "id": corpus_id})
        assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            request(url, token, "/api/answer?id=expired")
        assert error.value.code == 404


def test_multiple_cited_passages_show_one_document(
    storage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mmar_retriever import answer_jobs

    monkeypatch.setattr(
        answer_jobs,
        "search",
        lambda *args, **kwargs: [
            SimpleNamespace(
                document_id="archive.txt", chunk_id=0, text="First passage"
            ),
            SimpleNamespace(
                document_id="archive.txt", chunk_id=1, text="Second passage"
            ),
        ],
    )
    model = FakeOCC()
    model.sources = [1, 2]
    with running(storage, model) as (url, token):
        corpus_id = request(url, token, "/api/corpora")["corpora"][0]["id"]
        job = request(
            url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
        )
        result = wait_answer(url, token, job["id"])["result"]
        assert result["sources"] == [1, 2]
        assert result["documents"] == ["archive.txt"]
        assert "evidence" not in result


def test_active_answer_can_be_recovered_after_page_reload(storage: Path) -> None:
    import json

    model = FakeOCC()
    model.release.clear()
    with running(storage, model) as (url, token):
        corpus_id = request(url, token, "/api/corpora")["corpora"][0]["id"]
        assert request(url, token, "/api/answer/active") == {"job": None}
        try:
            job = request(
                url,
                token,
                "/api/answer",
                {
                    "id": corpus_id,
                    "question": "When did the archive open?",
                    "top_k": 2,
                },
            )
            assert model.entered.wait(timeout=5)
            # A new page can discover the job without knowing its ID.
            recovered = request(url, token, "/api/answer/active")["job"]
            assert recovered["id"] == job["id"]
            assert recovered["corpus_id"] == corpus_id
            assert recovered["question"] == "When did the archive open?"
            assert recovered["top_k"] == 2
            assert recovered["started_at"] > 0
            assert recovered["reasoning"] == "Checking the archive date."
            with pytest.raises(HTTPError) as error:
                request(
                    url,
                    token,
                    "/api/answer",
                    {"id": corpus_id, "question": "Other question"},
                )
            assert error.value.code == 409
            assert json.loads(error.value.read())["job_id"] == job["id"]
            with pytest.raises(HTTPError) as error:
                request(url, "wrong", "/api/answer/active")
            assert error.value.code == 403
        finally:
            model.release.set()
        assert wait_answer(url, token, job["id"])["phase"] == "ready"
        assert request(url, token, "/api/answer/active") == {"job": None}
        assert (
            request(url, token, "/api/answer?id=" + job["id"])["result"]["answer"]
            == "1994"
        )
        assert len(model.calls) == 1
    # After a server restart a remembered browser ID is explicitly expired.
    with running(storage, model) as (url, token):
        assert request(url, token, "/api/answer/active") == {"job": None}
        with pytest.raises(HTTPError) as error:
            request(url, token, "/api/answer?id=" + job["id"])
        assert error.value.code == 404


def test_cancel_generation_and_ask_again(storage: Path) -> None:
    model = FakeOCC()
    model.release.clear()
    with running(storage, model) as (url, token):
        corpus_id = request(url, token, "/api/corpora")["corpora"][0]["id"]
        try:
            job = request(
                url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
            )
            assert model.entered.wait(timeout=5)
            with pytest.raises(HTTPError) as error:
                request(url, "wrong", "/api/answer/cancel", {"id": job["id"]})
            assert error.value.code == 403
            stopping = request(url, token, "/api/answer/cancel", {"id": job["id"]})
            assert stopping["phase"] == "cancelling"
            stopped = wait_answer(url, token, job["id"])
            assert stopped["phase"] == "cancelled"
            assert stopped["metrics"]["answer_tokens"] == 8
            assert stopped["reasoning"] == "Checking the archive date."
            assert "result" not in stopped and "error" not in stopped
            assert request(url, token, "/api/answer/active") == {"job": None}
            assert (
                request(url, token, "/api/answer/cancel", {"id": job["id"]})["phase"]
                == "cancelled"
            )
            model.release.set()
            new = request(
                url,
                token,
                "/api/answer",
                {"id": corpus_id, "question": "When did the archive open?"},
            )
            assert wait_answer(url, token, new["id"])["phase"] == "ready"
            assert len(model.calls) == 2
            assert (
                request(url, token, "/api/answer/cancel", {"id": new["id"]})["phase"]
                == "ready"
            )
            with pytest.raises(HTTPError) as error:
                request(url, token, "/api/answer/cancel", {"id": "missing"})
            assert error.value.code == 404
        finally:
            model.release.set()


def test_cancel_while_retrieving_keeps_model_reserved_until_worker_stops(
    storage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mmar_retriever import answer_jobs

    entered, release = Event(), Event()
    from mmar_retriever.index import search as original_search

    def blocked_search(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(timeout=10)
        return original_search(*args, **kwargs)

    monkeypatch.setattr(answer_jobs, "search", blocked_search)
    model = FakeOCC()
    with running(storage, model) as (url, token):
        corpus_id = request(url, token, "/api/corpora")["corpora"][0]["id"]
        try:
            job = request(
                url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
            )
            assert entered.wait(timeout=5)
            request(url, token, "/api/answer/cancel", {"id": job["id"]})
            assert (
                request(url, token, "/api/answer/active")["job"]["phase"]
                == "cancelling"
            )
            with pytest.raises(HTTPError) as error:
                request(
                    url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
                )
            assert error.value.code == 409
        finally:
            release.set()
        assert wait_answer(url, token, job["id"])["phase"] == "cancelled"
        assert model.calls == []
