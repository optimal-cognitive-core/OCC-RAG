"""Example downloads preserve existing data and do not publish partial results."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "download_example_data.py"


@pytest.fixture
def downloader() -> ModuleType:
    spec = importlib.util.spec_from_file_location("download_example_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def populate(output: str) -> list[str]:
    root = Path(output)
    paths = []
    for name in ("literature", "medicine", "mixed", "sports"):
        path = root / name / "facts.txt"
        path.parent.mkdir(parents=True)
        path.write_text(f"Facts about {name}.")
        paths.append(str(path))
    return paths


@pytest.mark.parametrize("existing_empty", [False, True])
def test_download_preserves_corpus_layout(
    downloader: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing_empty: bool,
) -> None:
    output = tmp_path / "data"
    if existing_empty:
        output.mkdir()

    def download(**kwargs: Any) -> list[str]:
        return populate(kwargs["output"])

    monkeypatch.setattr(downloader.gdown, "download_folder", download)
    assert downloader.download_examples(output) == 4
    assert (output / "mixed" / "facts.txt").read_text() == "Facts about mixed."
    assert len(list(output.glob("*/*.txt"))) == 4
    assert not list(tmp_path.glob(".example-data-*"))


def test_existing_data_is_not_overwritten(
    downloader: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "data"
    output.mkdir()
    sentinel = output / "my-document.txt"
    sentinel.write_text("Keep my document.")

    def download(**kwargs: Any) -> None:
        pytest.fail("Must reject existing data before accessing the network")

    monkeypatch.setattr(downloader.gdown, "download_folder", download)
    with pytest.raises(ValueError, match="new or empty"):
        downloader.download_examples(output)
    assert sentinel.read_text() == "Keep my document."


@pytest.mark.parametrize("failure", ["network", "empty", "incomplete", "zero_bytes"])
def test_failed_download_leaves_destination_empty(
    downloader: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    output = tmp_path / "data"
    output.mkdir()

    def download(**kwargs: Any) -> list[str] | None:
        files = populate(kwargs["output"])
        if failure == "network":
            raise RuntimeError("Connection lost")
        if failure == "empty":
            return None
        if failure == "incomplete":
            Path(files[-1]).unlink()
            return files[:-1]
        Path(files[-1]).write_bytes(b"")
        return files

    monkeypatch.setattr(downloader.gdown, "download_folder", download)
    with pytest.raises((ValueError, RuntimeError)):
        downloader.download_examples(output)
    assert output.is_dir() and not list(output.iterdir())
    assert not list(tmp_path.glob(".example-data-*"))


def test_cli_reports_download_failure(
    downloader: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def download(**kwargs: Any) -> None:
        return None

    monkeypatch.setattr(downloader.gdown, "download_folder", download)
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--output-dir", str(tmp_path / "data")]
    )
    with pytest.raises(SystemExit) as error:
        downloader.main()
    assert error.value.code == 1
    captured = capsys.readouterr()
    assert "Could not download example data" in captured.err
    assert "Downloaded" not in captured.out
