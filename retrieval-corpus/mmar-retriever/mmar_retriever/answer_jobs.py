"""Bounded background answer jobs sharing one OCC model."""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path
from threading import Event, Lock, Thread
from time import time
from typing import Any
from uuid import uuid4

from mmar_retriever.index import search
from mmar_retriever.occ import Answerer, GenerationCancelled, check_cancelled


class AnswerBusyError(RuntimeError):
    def __init__(self, job_id: str) -> None:
        super().__init__("Another answer is being generated. Reconnecting to it.")
        self.job_id = job_id


class AnswerJobs:
    def __init__(self, answerer: Answerer) -> None:
        self.answerer = answerer
        self._lock = Lock()
        self._active: str | None = None
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancellations: dict[str, Event] = {}

    def start(
        self, index: Path, question: str, limit: int, *, corpus_id: str = ""
    ) -> str:
        with self._lock:
            if self._active:
                raise AnswerBusyError(self._active)
            while len(self._jobs) >= 32:
                del self._jobs[next(iter(self._jobs))]
            job_id = uuid4().hex
            self._jobs[job_id] = {
                "id": job_id,
                "phase": "searching",
                "corpus_id": corpus_id,
                "question": question,
                "top_k": limit,
                "started_at": time(),
            }
            self._active = job_id
            cancel = self._cancellations[job_id] = Event()
        Thread(
            target=self._run, args=(job_id, index, question, limit, cancel), daemon=True
        ).start()
        return job_id

    def active(self) -> dict[str, Any] | None:
        with self._lock:
            return deepcopy(self._jobs[self._active]) if self._active else None

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)
            return deepcopy(self._jobs[job_id])

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(job_id)
            if self._active == job_id:
                self._cancellations[job_id].set()
                self._jobs[job_id]["phase"] = "cancelling"
            return deepcopy(self._jobs[job_id])

    def _update(self, job_id: str, **values: Any) -> None:
        with self._lock:
            if self._jobs[job_id]["phase"] == "cancelling":
                values.pop("phase", None)
            self._jobs[job_id].update(values)

    def _finish(self, job_id: str, **values: Any) -> None:
        # Release the model together with the terminal state, never before it stops.
        with self._lock:
            cancel = self._cancellations.pop(job_id)
            if cancel.is_set():
                values = {"phase": "cancelled"}
            self._jobs[job_id].update(values)
            if self._active == job_id:
                self._active = None

    def _run(
        self, job_id: str, index: Path, question: str, limit: int, cancel: Event
    ) -> None:
        try:
            check_cancelled(cancel)
            hits = search(index, question, limit=limit)
            check_cancelled(cancel)
            if hits:
                answer = self.answerer.answer(
                    question,
                    [{"text": hit.text} for hit in hits],
                    progress=lambda phase: self._update(job_id, phase=phase),
                    on_stream=lambda update: self._update(job_id, **update),
                    cancel=cancel,
                )
            else:
                answer = {
                    "status": "UNANSWERABLE",
                    "answer": "No relevant passages found.",
                    "full_answer": "Try rephrasing your question or adding documents to the corpus.",
                    "sources": [],
                }
            check_cancelled(cancel)
            documents = list(
                dict.fromkeys(
                    hits[source - 1].document_id for source in answer["sources"]
                )
            )
            self._finish(
                job_id,
                phase="ready",
                result={
                    **answer,
                    "documents": documents,
                    "model_used": bool(hits),
                },
            )
        except GenerationCancelled:
            self._finish(job_id, phase="cancelled")
        except Exception as error:
            logging.getLogger(__name__).exception("Answer generation failed")
            message = (
                str(error)
                if isinstance(error, (ValueError, RuntimeError))
                else "Answer generation failed. Check the service log."
            )
            self._finish(job_id, phase="error", error=message)
