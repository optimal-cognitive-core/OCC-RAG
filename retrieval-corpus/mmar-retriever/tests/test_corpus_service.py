"""Existing-index service: no builds, shared OCC answers and cancellation."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from service_helpers import request
from test_answer_service import FakeOCC, wait_answer

from mmar_retriever.corpus_service import create_corpus_server
from mmar_retriever.corpus_store import CorpusStore
from mmar_retriever.existing_indexes import ExistingIndexes


@pytest.fixture
def built(tmp_path: Path) -> tuple[Path, Path]:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "badminton_rules.txt").write_text("The archive opened in 1994.")
    store = CorpusStore(tmp_path / "indexes")
    store.create("mixed", str(documents), "en", background=False)
    (documents / "badminton_rules.txt").unlink()
    documents.rmdir()
    return store.directory / "mixed", store.index("mixed")


@contextmanager
def running(model: FakeOCC, indexes_dir: Path) -> Iterator[tuple[str, str, str]]:
    server = create_corpus_server(port=0, answerer=model, indexes_dir=indexes_dir)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(url, timeout=5) as response:
            page = response.read().decode()
        match = re.search(r"const token = '([^']+)'", page)
        assert match
        yield url, match.group(1), page
    finally:
        model.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_open_manifest_and_raw_index_without_sources(built: tuple[Path, Path]) -> None:
    folder, index = built
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    store = ExistingIndexes()
    corpus_id = store.open(str(folder))
    assert store.index(corpus_id) == index
    assert store.open(str(index)) == corpus_id
    rows = store.list_corpora()
    assert len(rows) == 1
    assert rows[0]["files"] == ["badminton_rules.txt"]
    assert rows[0]["chunk_count"] == 1
    assert rows[0]["searchable"]
    assert before == {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_relative_paths_and_bad_indexes(
    built: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, index = built
    monkeypatch.chdir(folder.parent)
    store = ExistingIndexes()
    corpus_id = store.open(folder.name)
    assert store.index(corpus_id) == index
    for value in ("", " ", str(tmp_path), str(tmp_path / "missing")):
        with pytest.raises((ValueError, OSError)):
            store.open(value)
    with pytest.raises(ValueError, match="first"):
        store.index("unknown")
    assert len(store.list_corpora()) == 1


@pytest.mark.parametrize("relative", ["../outside", "/tmp/outside", "", None])
def test_invalid_manifest(tmp_path: Path, relative: str | None) -> None:
    (tmp_path / "corpus.json").write_text(json.dumps({"index_path": relative}))
    with pytest.raises(ValueError):
        ExistingIndexes().open(str(tmp_path))


def test_service_answers_and_disables_builds(
    built: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, _ = built

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "The existing-index service must not initialize CorpusStore"
        )

    monkeypatch.setattr(CorpusStore, "__init__", forbidden)
    model = FakeOCC()
    with running(model, folder.parent) as (url, token, page):
        assert 'id="open-form"' not in page
        assert 'id="index-path"' not in page
        assert 'id="corpus"' in page
        assert 'id="corpus-info"' not in page
        assert "Opened indexes" not in page
        assert 'id="create-form"' not in page
        assert 'id="create-button"' not in page
        assert 'id="rebuild-button"' not in page
        assert 'id="language"' not in page
        assert 'id="stop-button"' in page
        rows = request(url, token, "/api/corpora")["corpora"]
        assert [row["name"] for row in rows] == ["mixed"]
        corpus_id = rows[0]["id"]
        for path in ("/api/create", "/api/rebuild", "/api/open"):
            with pytest.raises(HTTPError) as error:
                request(url, token, path, {})
            assert error.value.code == 404
        with pytest.raises(HTTPError) as error:
            request(
                url, "invalid", "/api/answer", {"id": corpus_id, "question": "archive"}
            )
        assert error.value.code == 403
        assert request(url, token, "/api/corpora")["corpora"][0]["files"] == [
            "badminton_rules.txt"
        ]
        with pytest.raises(HTTPError) as error:
            request(url, token, "/api/answer", {"id": "missing", "question": "archive"})
        assert error.value.code == 400
        job = request(
            url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
        )
        result = wait_answer(url, token, job["id"])["result"]
        assert result["answer"] == "1994"
        assert result["documents"] == ["badminton_rules.txt"]
        assert result["metrics"]["answer_tokens"] == 20
        assert result["reasoning"]
        model.release.clear()
        model.entered.clear()
        job = request(
            url, token, "/api/answer", {"id": corpus_id, "question": "archive"}
        )
        assert model.entered.wait(timeout=5)
        assert request(url, token, "/api/answer/active")["job"]["id"] == job["id"]
        request(url, token, "/api/answer/cancel", {"id": job["id"]})
        assert wait_answer(url, token, job["id"])["phase"] == "cancelled"


def test_discovery_refreshes_ready_folders_without_writes(
    built: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, index = built
    (folder.parent / "empty").mkdir()
    (folder.parent / "incomplete").mkdir()
    (folder.parent / "incomplete" / "corpus.json").write_text("{}")
    (folder.parent / "broken").mkdir()
    (folder.parent / "broken" / "corpus.json").write_text("invalid json")
    before = {p: p.read_bytes() for p in folder.parent.rglob("*") if p.is_file()}
    store = ExistingIndexes(folder.parent)
    calls: list[str] = []
    original = store.open

    def track(path: str) -> str:
        calls.append(path)
        return original(path)

    monkeypatch.setattr(store, "open", track)
    rows = store.list_corpora()
    assert [row["name"] for row in rows] == ["mixed"]
    first_id = rows[0]["id"]
    assert store.index(first_id) == index
    assert store.list_corpora() == rows
    assert len(calls) == 1  # Polling does not reread every stored passage.
    assert before == {
        p: p.read_bytes() for p in folder.parent.rglob("*") if p.is_file()
    }
    # A newly saved raw index appears without restarting.
    raw = folder.parent / "raw"
    shutil.copytree(index, raw)
    assert [row["name"] for row in store.list_corpora()] == ["mixed", "raw"]
    # A new active version in the manifest replaces the old selection.
    replacement = folder / "versions" / "replacement" / "index"
    shutil.copytree(index, replacement)
    manifest = folder / "corpus.json"
    data = json.loads(manifest.read_text())
    data["index_path"] = str(replacement.relative_to(folder))
    manifest.write_text(json.dumps(data))
    rows = store.list_corpora()
    assert rows[0]["id"] != first_id
    assert store.index(rows[0]["id"]) == replacement
    shutil.rmtree(raw)
    assert [row["name"] for row in store.list_corpora()] == ["mixed"]


def test_missing_index_directory_is_not_created(tmp_path: Path) -> None:
    directory = tmp_path / "missing"
    assert ExistingIndexes(directory).list_corpora() == []
    assert not directory.exists()
