"""CLI creation, explicit rebuilds, and preservation of existing indexes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mmar_retriever.index import search

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_corpus_index.py"


def run(documents: Path, output: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(documents),
            "--index_name",
            output.name,
            *flags,
        ],
        cwd=output.parent.parent,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_create_skip_rebuild_and_failed_rebuild(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "facts.json"
    source.write_text('{"text":"Oldmarker"}')
    output = tmp_path / "indexes" / "sample"
    first = run(documents, output)
    assert first.returncode == 0, first.stderr
    result = json.loads(first.stdout)
    assert result["status"] == "built"
    assert Path(result["corpus"]) == output
    assert json.loads((output / "corpus.json").read_text())["language"] == "en"
    old_index = Path(result["index"])
    assert search(old_index, "Oldmarker")
    before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    source.write_text('{"text":"Newmarker"}')
    skipped = run(documents, output)
    assert skipped.returncode == 0, skipped.stderr
    assert "already exists" in skipped.stdout and "--rebuild" in skipped.stdout
    assert before == {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    rebuilt = run(documents, output, "--rebuild")
    assert rebuilt.returncode == 0, rebuilt.stderr
    result = json.loads(rebuilt.stdout)
    assert result["status"] == "rebuilt"
    new_index = Path(result["index"])
    assert new_index != old_index
    assert search(new_index, "Newmarker")
    assert not search(new_index, "Oldmarker")
    assert search(old_index, "Oldmarker")
    (documents / "broken.docx").write_bytes(b"Invalid Word document")
    failed = run(documents, output, "--rebuild")
    assert failed.returncode != 0
    manifest = json.loads((output / "corpus.json").read_text())
    assert output / manifest["index_path"] == new_index
    assert search(new_index, "Newmarker")


@pytest.mark.parametrize("mismatch", ["folder", "language"])
def test_rebuild_rejects_different_corpus_settings(
    tmp_path: Path, mismatch: str
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "note.txt").write_text("Archive marker")
    output = tmp_path / "indexes" / "index"
    first = run(documents, output)
    assert first.returncode == 0, first.stderr
    before = (output / "corpus.json").read_bytes()
    if mismatch == "folder":
        documents = tmp_path / "other"
        documents.mkdir()
        flags = ["--rebuild"]
    else:
        flags = ["--rebuild", "--language", "cyrillic"]
    failed = run(documents, output, *flags)
    assert failed.returncode != 0
    assert "same document folder and OCR language" in failed.stderr
    assert (output / "corpus.json").read_bytes() == before


@pytest.mark.parametrize("rebuild", [False, True])
@pytest.mark.parametrize("filename", ["notes.txt", "corpus.json"])
def test_build_does_not_overwrite_unrecognized_folder(
    tmp_path: Path, rebuild: bool, filename: str
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "note.txt").write_text("Archive marker")
    output = tmp_path / "indexes" / "index"
    output.mkdir(parents=True)
    sentinel = output / filename
    sentinel.write_text("Keep this file")
    failed = run(documents, output, *(["--rebuild"] if rebuild else []))
    assert failed.returncode != 0
    assert "not a recognized corpus" in failed.stderr
    assert list(output.iterdir()) == [sentinel]
    assert sentinel.read_text() == "Keep this file"


@pytest.mark.parametrize("rebuild", [False, True])
def test_build_leaves_neighboring_corpus_untouched(
    tmp_path: Path, rebuild: bool
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "note.txt").write_text("Archive marker")
    output = tmp_path / "indexes" / "target"
    if rebuild:
        first = run(documents, output)
        assert first.returncode == 0, first.stderr

    neighbor = output.parent / "neighbor"
    neighbor.mkdir(parents=True)
    manifest = neighbor / "corpus.json"
    manifest.write_text(
        json.dumps(
            {
                "id": "neighbor",
                "name": "Neighbor",
                "source_dir": str(documents),
                "status": "building",
            }
        )
    )
    before = manifest.read_bytes()

    result = run(documents, output, *(["--rebuild"] if rebuild else []))

    assert result.returncode == 0, result.stderr
    assert manifest.read_bytes() == before
    assert search(Path(json.loads(result.stdout)["index"]), "Archive")


@pytest.mark.parametrize("rebuild", [False, True])
def test_build_in_existing_empty_folder(tmp_path: Path, rebuild: bool) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "note.txt").write_text("Archive marker")
    output = tmp_path / "indexes" / "sample"
    output.mkdir(parents=True)

    result = run(documents, output, *(["--rebuild"] if rebuild else []))

    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["status"] == "built"
    manifest = json.loads((output / "corpus.json").read_text())
    assert manifest["status"] == "ready"
    assert output / manifest["index_path"] == Path(data["index"])
    assert search(Path(data["index"]), "Archive")


def test_incomplete_corpus_is_not_reported_as_existing_index(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "broken.docx"
    source.write_bytes(b"Invalid Word document")
    output = tmp_path / "indexes" / "sample"
    first = run(documents, output)
    assert first.returncode != 0
    source.unlink()
    (documents / "note.txt").write_text("Archive marker")

    skipped = run(documents, output)

    assert skipped.returncode != 0
    assert "--rebuild" in skipped.stderr
    rebuilt = run(documents, output, "--rebuild")
    assert rebuilt.returncode == 0, rebuilt.stderr
    assert search(Path(json.loads(rebuilt.stdout)["index"]), "Archive")
