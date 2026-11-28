"""Open existing MMAR indexes without building or updating corpora."""

from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Any

import tantivy
from mmar_indexer import Index


class ExistingIndexes:
    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = (
            Path(directory).expanduser().resolve() if directory is not None else None
        )
        self._discovered: dict[Path, tuple[tuple[Path, int, int], str]] = {}
        self._lock = RLock()
        self._indexes: dict[str, Path] = {}
        self._corpora: dict[str, dict[str, Any]] = {}

    def open(self, path: str) -> str:
        if not path.strip():
            raise ValueError("Enter a path to an existing index")
        folder = Path(path.strip()).expanduser().resolve()
        index_path = self._resolve_index(folder)
        name = folder.name
        Index.open(index_path)
        # Read document names from the selected version, not the source directory.
        backend = tantivy.Index.open(str(index_path))
        searcher = backend.searcher()
        files = set()
        for offset in range(0, searcher.num_docs, 1000):
            hits = searcher.search(tantivy.Query.all_query(), limit=1000, offset=offset)
            for _, address in hits.hits:
                document = searcher.doc(address).to_dict()
                files.add(document["document_id"][0].decode())
        corpus_id = sha256(str(index_path).encode()).hexdigest()[:24]
        with self._lock:
            self._indexes[corpus_id] = index_path
            self._corpora[corpus_id] = {
                "id": corpus_id,
                "name": name,
                "source_dir": str(folder),
                "index_path": str(index_path),
                "status": "ready",
                "searchable": True,
                "files": sorted(files),
                "chunk_count": searcher.num_docs,
                "built_at": "",
                "error": "",
            }
        return corpus_id

    @staticmethod
    def _resolve_index(folder: Path) -> Path:
        index_path = folder
        manifest = folder / "corpus.json"
        if manifest.is_file():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            relative = data.get("index_path") if isinstance(data, dict) else None
            if not isinstance(relative, str) or not relative:
                raise ValueError("This corpus has no completed index")
            index_path = (folder / relative).resolve()
            if Path(relative).is_absolute() or not index_path.is_relative_to(folder):
                raise ValueError("The index path must be inside the corpus folder")
        return index_path

    def _discover(self) -> None:
        if self.directory is None:
            return
        discovered: dict[Path, tuple[tuple[Path, int, int], str]] = {}
        folders = sorted(self.directory.iterdir()) if self.directory.is_dir() else []
        for folder in folders:
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            try:
                index_path = self._resolve_index(folder)
                metadata = (index_path / "meta.json").stat()
                signature = (index_path, metadata.st_mtime_ns, metadata.st_size)
                cached = self._discovered.get(folder)
                if cached is not None and cached[0] == signature:
                    corpus_id = cached[1]
                else:
                    corpus_id = self.open(str(folder))
                discovered[folder] = (signature, corpus_id)
            except (OSError, ValueError, RuntimeError, UnicodeError):
                # Incomplete or invalid indexes must not prevent using ready ones.
                continue
        active = {corpus_id for _, corpus_id in discovered.values()}
        self._indexes = {
            key: value for key, value in self._indexes.items() if key in active
        }
        self._corpora = {
            key: value for key, value in self._corpora.items() if key in active
        }
        self._discovered = discovered

    def index(self, corpus_id: str) -> Path:
        with self._lock:
            if corpus_id not in self._indexes:
                raise ValueError("Open an existing index first")
            return self._indexes[corpus_id]

    def list_corpora(self) -> list[dict[str, Any]]:
        with self._lock:
            self._discover()
            return deepcopy(sorted(self._corpora.values(), key=lambda row: row["name"]))
