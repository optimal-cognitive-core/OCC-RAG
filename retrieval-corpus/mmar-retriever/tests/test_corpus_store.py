"""Corpus creation, discovery and safe index replacement outside the service."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from mmar_retriever import corpus_store
from mmar_retriever.corpus import build_corpus_index
from mmar_retriever.corpus_store import CorpusStore
from mmar_retriever.index import IndexBuildResult, search


def wait_ready(store: CorpusStore) -> dict[str, Any]:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        row = store.list_corpora()[0]
        if row["status"] != "building":
            return row
        time.sleep(0.02)
    raise AssertionError("Build did not finish")


def test_rebuild_keeps_old_index_until_success_and_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "first.txt").write_text("Oldmarker")
    store = CorpusStore(tmp_path / "storage")
    corpus_id = store.create("Test", str(documents), "en")
    assert wait_ready(store)["status"] == "ready"
    old_index = store.index(corpus_id)
    entered, release = Event(), Event()
    build = build_corpus_index

    def paused(*args: Any, **kwargs: Any) -> IndexBuildResult:
        entered.set()
        assert release.wait(timeout=10)
        return build(*args, **kwargs)

    monkeypatch.setattr(corpus_store, "build_corpus_index", paused)
    (documents / "first.txt").unlink()
    (documents / "second.txt").write_text("Newmarker")
    store.rebuild(corpus_id)
    try:
        assert entered.wait(timeout=5)
        assert store.list_corpora()[0]["status"] == "building"
        assert search(store.index(corpus_id), "Oldmarker")
        with pytest.raises(ValueError, match="already running"):
            store.rebuild(corpus_id)
    finally:
        release.set()
    assert wait_ready(store)["status"] == "ready"
    assert store.index(corpus_id) != old_index
    assert search(old_index, "Oldmarker")
    assert not search(store.index(corpus_id), "Oldmarker")
    assert search(store.index(corpus_id), "Newmarker")
    successful_index = store.index(corpus_id)
    (documents / "broken.docx").write_bytes(b"invalid DOCX")
    store.rebuild(corpus_id)
    assert wait_ready(store)["status"] == "error"
    assert store.index(corpus_id) == successful_index
    assert search(store.index(corpus_id), "Newmarker")
    restarted = CorpusStore(store.directory)
    assert restarted.index(corpus_id) == successful_index


def test_restart_marks_interrupted_build_as_retryable(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    storage.mkdir()
    folder = storage / "example"
    folder.mkdir()
    (folder / "corpus.json").write_text(
        json.dumps(
            {
                "id": "example",
                "name": "Example",
                "source_dir": str(tmp_path),
                "status": "building",
            }
        )
    )
    store = CorpusStore(storage)
    assert store.list_corpora()[0]["status"] == "error"
    assert "interrupted" in str(store.list_corpora()[0]["error"])
    assert not store.list_corpora()[0]["searchable"]


def test_discovery_move_and_invalid_folders(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "notes.txt").write_text("Discoverable nebula")
    store = CorpusStore(tmp_path / "original")
    corpus_id = store.create("My corpus", str(documents), "en", background=False)
    assert corpus_id == "My_corpus"
    folder = store.directory / corpus_id
    manifest = json.loads((folder / "corpus.json").read_text())
    assert not Path(manifest["index_path"]).is_absolute()
    assert not (store.directory / "corpora.json").exists()

    destination = tmp_path / "indexes"
    destination.mkdir()
    shutil.move(str(folder), destination / "renamed")
    shutil.rmtree(documents)
    (destination / "unrelated").mkdir()
    broken = destination / "broken"
    broken.mkdir()
    (broken / "corpus.json").write_text("not json")
    for name, index_path in [("missing", "index"), ("outside", "../../index")]:
        invalid = destination / name
        invalid.mkdir()
        (invalid / "corpus.json").write_text(
            json.dumps(
                {
                    **manifest,
                    "index_path": index_path,
                }
            )
        )
    reopened = CorpusStore(destination)
    assert [c["id"] for c in reopened.list_corpora()] == ["renamed"]
    assert search(reopened.index("renamed"), "nebula")
    shutil.rmtree(destination / "renamed")
    assert CorpusStore(destination).list_corpora() == []


def test_duplicate_folder_is_not_overwritten(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "notes.txt").write_text("Nebula")
    store = CorpusStore(tmp_path / "indexes")
    corpus_id = store.create("Test", str(documents), "en", background=False)
    index = store.index(corpus_id)
    with pytest.raises(ValueError, match="already exists"):
        store.create("Test", str(documents), "en")
    assert store.index(corpus_id) == index
    assert search(index, "nebula")


def test_synchronous_rebuild_waits_and_reports_failure(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "notes.txt"
    source.write_text("Oldmarker")
    store = CorpusStore(tmp_path / "indexes")
    corpus_id = store.create("Test", str(documents), "en", background=False)
    old_index = store.index(corpus_id)
    source.write_text("Newmarker")
    store.rebuild(corpus_id, background=False)
    assert store.list_corpora()[0]["status"] == "ready"
    assert store.index(corpus_id) != old_index
    assert search(store.index(corpus_id), "Newmarker")
    assert not search(store.index(corpus_id), "Oldmarker")
    ready_index = store.index(corpus_id)
    source.write_text("")
    with pytest.raises(ValueError, match="no images, DOCX, or readable text files"):
        store.rebuild(corpus_id, background=False)
    assert store.index(corpus_id) == ready_index
    assert search(ready_index, "Newmarker")
