"""Check the separate corpus-build and search-server workflows."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from queue import Queue
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from service_helpers import request

from mmar_retriever.corpus_store import CorpusStore

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "scripts" / "build_corpus_index.py"
SERVE = ROOT / "scripts" / "service-occ-2b.py"


def _run(
    script: Path, *args: str, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


@pytest.mark.parametrize("script", [BUILD])
def test_commands_require_explicit_paths(script: Path) -> None:
    result = _run(script)
    assert result.returncode == 2
    assert "required" in result.stderr


def test_build_requires_explicit_index_name(tmp_path: Path) -> None:
    result = _run(BUILD, str(tmp_path))
    assert result.returncode == 2
    assert "--index_name" in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options", [("--max-new-tokens", "0"), ("--context-size", "100")]
)
def test_service_rejects_invalid_generation_limits(options: tuple[str, ...]) -> None:
    result = _run(SERVE, *options)
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert "Open http" not in result.stdout


def test_build_then_serve_without_source_documents(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "example.txt").write_text("Nebula retrieval example")

    output = tmp_path / "indexes" / "corpus_output"
    result = _run(BUILD, str(documents), "--index_name", output.name, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    built = json.loads(result.stdout)
    assert built["status"] == "built"
    assert built["prepared_chunks"] > 0
    index = Path(built["index"])
    assert index.is_relative_to(output / "versions")
    assert (index.parent / "chunks.json").is_file()
    assert (output / "corpus.json").is_file()
    assert CorpusStore(output.parent).index(output.name) == index

    # The HTML command must depend only on the persisted index.
    shutil.rmtree(documents)
    shutil.rmtree(index.parent / "proc_json", ignore_errors=True)
    (index.parent / "chunks.json").unlink()
    server = subprocess.Popen(
        [
            sys.executable,
            str(SERVE),
            "--indexes-dir",
            str(output.parent),
            "--port",
            "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ready: Queue[str] = Queue()

    def read_address() -> None:
        assert server.stdout is not None
        ready.put(server.stdout.readline())

    Thread(target=read_address, daemon=True).start()
    try:
        line = ready.get(timeout=20)
        assert line.startswith("Open http://127.0.0.1:"), line
        url = line.split()[1]
        with urlopen(url, timeout=5) as response:
            assert response.status == 200
            page = response.read().decode()
        assert 'id="corpus"' in page and 'id="create-form"' not in page
        assert "OCC-RAG-2B model" in page
        match = re.search(r"const token = '([^']+)'", page)
        assert match
        token = match.group(1)
        rows = request(url, token, "/api/corpora")["corpora"]
        assert [row["name"] for row in rows] == [output.name]
        corpus_id = rows[0]["id"]
        for question in ("Nebula", "Вопрос: Nebula", 'Что значит "Nebula?', "Nebula ("):
            result = request(
                url,
                token,
                "/api/search",
                {"id": corpus_id, "question": question, "top_k": 3},
            )
            assert result["hits"][0]["filename"] == "example.txt"
            assert set(result["hits"][0]) == {"filename", "text"}
            assert "Nebula retrieval example" in result["hits"][0]["text"]
        assert (
            request(
                url, token, "/api/search", {"id": corpus_id, "question": '*:* "?!'}
            )["hits"]
            == []
        )
        # Missing files produce an HTTP error instead of a dropped connection.
        shutil.rmtree(index)
        with pytest.raises(HTTPError) as failure:
            request(url, token, "/api/search", {"id": corpus_id, "question": "Nebula"})
        assert failure.value.code == 400
        assert not documents.exists()
        assert not (index.parent / "chunks.json").exists()
    finally:
        server.terminate()
        server.communicate(timeout=10)


def test_service_starts_without_an_index_argument(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    server = subprocess.Popen(
        [sys.executable, str(SERVE), "--indexes-dir", str(storage), "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ready: Queue[str] = Queue()

    def read_address() -> None:
        assert server.stdout is not None
        ready.put(server.stdout.readline())

    Thread(target=read_address, daemon=True).start()
    try:
        line = ready.get(timeout=20)
        assert line.startswith("Open http://127.0.0.1:"), line
        with urlopen(line.split()[1], timeout=5) as response:
            assert response.status == 200
            assert 'id="corpus"' in response.read().decode()
        assert not storage.exists()
    finally:
        server.terminate()
        server.communicate(timeout=10)


@pytest.mark.parametrize(
    "name", ["", ".", "..", "../outside", "/outside", "a/b", r"a\b"]
)
def test_build_rejects_paths_as_index_names(tmp_path: Path, name: str) -> None:
    result = _run(BUILD, str(tmp_path), "--index_name", name, cwd=tmp_path)
    assert result.returncode == 2
    assert "index name containing only" in result.stderr
    assert not list(tmp_path.iterdir())


def test_build_rejects_symlink_to_another_corpus(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    manifest = outside / "corpus.json"
    manifest.write_text('{"id":"sample", "status":"building"}')
    before = manifest.read_bytes()
    indexes = tmp_path / "indexes"
    indexes.mkdir()
    try:
        (indexes / "sample").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are not available")

    result = _run(BUILD, str(tmp_path), "--index_name", "sample", cwd=tmp_path)

    assert result.returncode == 2
    assert "symbolic link" in result.stderr
    assert manifest.read_bytes() == before
