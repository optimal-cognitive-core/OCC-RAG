"""Old versions can be removed without damaging the active index."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mmar_retriever.corpus_store import CorpusStore
from mmar_retriever.index import search

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "cleanup_corpus_versions.py"


def run(folder: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(folder), *flags],
        capture_output=True,
        text=True,
        timeout=20,
    )


def snapshot(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "facts.txt"
    source.write_text("Oldmarker")
    store = CorpusStore(tmp_path / "indexes")
    corpus_id = store.create("sample", str(documents), "en", background=False)
    old_index = store.index(corpus_id)
    source.write_text("Newmarker")
    store.rebuild(corpus_id, background=False)
    return tmp_path / "indexes/sample", old_index, store.index(corpus_id)


def test_preview_cleanup_and_repeat(corpus: tuple[Path, Path, Path]) -> None:
    folder, old_index, active_index = corpus
    original = snapshot(folder)
    preview = run(folder, "--dry-run")
    assert preview.returncode == 0, preview.stderr
    assert f"Would remove: {old_index.parent}" in preview.stdout
    assert snapshot(folder) == original
    active_files = snapshot(active_index.parent)
    manifest = (folder / "corpus.json").read_bytes()
    result = run(folder)
    assert result.returncode == 0, result.stderr
    assert "Old versions removed: 1" in result.stdout
    assert not old_index.parent.exists()
    assert snapshot(active_index.parent) == active_files
    assert (folder / "corpus.json").read_bytes() == manifest
    assert search(active_index, "Newmarker")
    repeated = run(folder)
    assert repeated.returncode == 0, repeated.stderr
    assert "Old versions removed: 0" in repeated.stdout


@pytest.mark.parametrize("invalid", ["building", "path", "missing", "json", "symlink"])
def test_invalid_corpus_leaves_old_versions_intact(
    corpus: tuple[Path, Path, Path], invalid: str, tmp_path: Path
) -> None:
    folder, _, active_index = corpus
    manifest = folder / "corpus.json"
    data = json.loads(manifest.read_text())
    if invalid == "building":
        data["status"] = "building"
    elif invalid == "path":
        data["index_path"] = "../outside/index"
    elif invalid == "missing":
        data["index_path"] = f"versions/{'f' * 32}/index"
    elif invalid == "symlink":
        target = tmp_path / "outside"
        active_index.parent.rename(target)
        active_index.parent.symlink_to(target, target_is_directory=True)
    manifest.write_text("broken json" if invalid == "json" else json.dumps(data))
    before = snapshot(folder)
    result = run(folder)
    assert result.returncode == 2
    assert snapshot(folder) == before


def test_preserves_unknown_files_symlinks_and_interrupted_builds(
    corpus: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    folder, old_index, active_index = corpus
    versions = folder / "versions"
    notes = versions / "notes"
    notes.mkdir()
    (notes / "keep.txt").write_text("Keep this")
    interrupted = folder / ".building-unfinished"
    interrupted.mkdir()
    (interrupted / "keep.txt").write_text("Unfinished")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("External")
    link = versions / ("a" * 32)
    link.symlink_to(outside, target_is_directory=True)
    result = run(folder)
    assert result.returncode == 0, result.stderr
    assert not old_index.parent.exists()
    assert active_index.exists()
    assert (notes / "keep.txt").read_text() == "Keep this"
    assert (interrupted / "keep.txt").read_text() == "Unfinished"
    assert (outside / "keep.txt").read_text() == "External"
    assert link.is_symlink()
