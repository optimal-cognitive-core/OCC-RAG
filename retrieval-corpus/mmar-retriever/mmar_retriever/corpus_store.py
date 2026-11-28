"""Persistent local corpora with background builds and versioned indexes."""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock, Thread
from uuid import uuid4

from mmar_indexer import Index

from mmar_retriever.corpus import build_corpus_index, find_documents


@dataclass
class Corpus:
    id: str
    name: str
    source_dir: str
    language: str = "cyrillic"
    status: str = "building"
    index_path: str = ""
    files: list[str] = field(default_factory=list)
    building_files: list[str] = field(default_factory=list)
    chunk_count: int = 0
    built_at: str = ""
    completed: int = 0
    total: int = 0
    current_file: str = ""
    error: str = ""


class CorpusStore:
    def __init__(self, directory: str | Path, *, corpus_id: str | None = None) -> None:
        """Load saved corpora, optionally limited to one immediate child."""
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._corpora: dict[str, Corpus] = {}
        # Each immediate child is self-contained; there is no central registry.
        for folder in sorted(self.directory.iterdir()):
            if corpus_id is not None and folder.name != corpus_id:
                continue
            if (
                not folder.is_dir()
                or folder.is_symlink()
                or folder.name.startswith(".")
            ):
                continue
            manifest = folder / "corpus.json"
            if not manifest.is_file():
                continue
            try:
                row = json.loads(manifest.read_text(encoding="utf-8"))
                row["id"] = folder.name
                corpus = Corpus(**row)
                if not isinstance(corpus.index_path, str):
                    raise ValueError("Invalid index path")
                if corpus.index_path:
                    Index.open(self._index_path(corpus))
                elif corpus.status == "ready":
                    raise ValueError("Ready corpus has no index")
                if corpus.status == "building":
                    corpus.status = "error"
                    corpus.error = "The build was interrupted when the service stopped. Please retry."
                    self._save(corpus)
                self._corpora[corpus.id] = corpus
            except Exception as error:
                logging.getLogger(__name__).warning(
                    "Skipping invalid corpus %s: %s", folder, error
                )

    def _index_path(self, corpus: Corpus) -> Path:
        folder = self.directory / corpus.id
        relative = Path(corpus.index_path)
        index = (folder / relative).resolve()
        if relative.is_absolute() or not index.is_relative_to(folder.resolve()):
            raise ValueError("The index path must be inside the corpus folder")
        return index

    def _save(self, corpus: Corpus) -> None:
        manifest = self.directory / corpus.id / "corpus.json"
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(asdict(corpus), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(manifest)

    def list_corpora(self) -> list[dict[str, object]]:
        with self._lock:
            return [self._public(c) for c in self._corpora.values()]

    @staticmethod
    def _public(corpus: Corpus) -> dict[str, object]:
        data = asdict(corpus)
        data["searchable"] = bool(corpus.index_path)
        del data["index_path"]
        return data

    def _get(self, corpus_id: str) -> Corpus:
        if corpus_id not in self._corpora:
            raise ValueError("Corpus not found")
        return self._corpora[corpus_id]

    def index(self, corpus_id: str) -> Path:
        with self._lock:
            corpus = self._get(corpus_id)
            if not corpus.index_path:
                raise ValueError("Wait for the corpus build to finish")
            return self._index_path(corpus)

    def create(
        self,
        name: str,
        source_dir: str,
        language: str,
        *,
        directory_name: str | None = None,
        background: bool = True,
    ) -> str:
        if not name.strip():
            raise ValueError("Enter a corpus name")
        if not source_dir.strip():
            raise ValueError(
                "Enter a path to a folder containing images, DOCX, or readable text files"
            )
        if language not in ("cyrillic", "en"):
            raise ValueError("Select Russian or English for OCR")
        source = Path(source_dir).expanduser().resolve()
        documents = find_documents(source)
        if not documents:
            raise ValueError(
                "The selected folder contains no images, DOCX, or readable text files"
            )
        with self._lock:
            self._ensure_idle()
            corpus_id = directory_name or re.sub(r"[^\w-]+", "_", name.strip()).strip(
                "_"
            )
            if (
                not corpus_id
                or corpus_id.startswith(".")
                or Path(corpus_id).name != corpus_id
                or len(corpus_id.encode()) > 200
            ):
                raise ValueError(
                    "Enter a name that can be used as a corpus folder name"
                )
            folder = self.directory / corpus_id
            if (
                corpus_id in self._corpora
                or folder.is_symlink()
                or (folder.exists() and (not folder.is_dir() or any(folder.iterdir())))
            ):
                raise ValueError(
                    "The corpus folder already exists. Choose another name or rebuild the index."
                )
            folder.mkdir(exist_ok=True)
            corpus = Corpus(corpus_id, name.strip(), str(source), language)
            self._corpora[corpus.id] = corpus
            self._start(corpus, documents, background=background)
        if not background:
            self._build_sync(corpus.id, documents)
        return corpus.id

    def rebuild(self, corpus_id: str, *, background: bool = True) -> None:
        """Build a new version; use background=False to wait for completion."""
        with self._lock:
            self._ensure_idle()
            corpus = self._get(corpus_id)
            documents = find_documents(corpus.source_dir)
            if not documents:
                raise ValueError(
                    "The source folder contains no images, DOCX, or readable text files"
                )
            self._start(corpus, documents, background=background)
        if not background:
            self._build_sync(corpus_id, documents)

    def _build_sync(self, corpus_id: str, documents: list[Path]) -> None:
        self._build(corpus_id, documents)
        with self._lock:
            corpus = self._get(corpus_id)
            if corpus.status != "ready":
                raise ValueError(corpus.error)

    def _ensure_idle(self) -> None:
        if any(c.status == "building" for c in self._corpora.values()):
            raise ValueError(
                "A corpus build is already running. Wait for it to finish."
            )

    def _start(
        self, corpus: Corpus, documents: list[Path], *, background: bool = True
    ) -> None:
        corpus.status = "building"
        corpus.error = ""
        corpus.completed = 0
        corpus.total = len(documents)
        corpus.current_file = ""
        corpus.building_files = [p.name for p in documents]
        self._save(corpus)
        if background:
            Thread(target=self._build, args=(corpus.id, documents), daemon=True).start()

    def _build(self, corpus_id: str, documents: list[Path]) -> None:
        folder = self.directory / corpus_id
        version = uuid4().hex
        output = folder / f".building-{version}"
        published = folder / "versions" / version

        def progress(completed: int, total: int, current_file: str) -> None:
            with self._lock:
                corpus = self._get(corpus_id)
                corpus.completed = completed
                corpus.total = total
                corpus.current_file = current_file

        try:
            with self._lock:
                language = self._get(corpus_id).language
            result = build_corpus_index(
                documents, output, language=language, progress=progress
            )
            index = Path(result["index"])
            Index.open(index)
            published.parent.mkdir(exist_ok=True)
            output.rename(published)
            index = published / "index"
            with self._lock:
                corpus = self._get(corpus_id)
                # Publish a validated version atomically; old readers retain their path.
                ready = replace(
                    corpus,
                    status="ready",
                    index_path=str(index.relative_to(folder)),
                    files=[p.name for p in documents],
                    building_files=[],
                    chunk_count=result.get("prepared_chunks", 0),
                    built_at=datetime.now(UTC).isoformat(),
                    completed=len(documents),
                    current_file="",
                )
                self._corpora[corpus_id] = ready
                try:
                    self._save(ready)
                except OSError:
                    self._corpora[corpus_id] = corpus
                    raise
        except Exception as error:
            shutil.rmtree(output, ignore_errors=True)
            shutil.rmtree(published, ignore_errors=True)
            with self._lock:
                corpus = self._get(corpus_id)
                corpus.status = "error"
                corpus.error = str(error) or type(error).__name__
                corpus.current_file = ""
                self._save(corpus)
