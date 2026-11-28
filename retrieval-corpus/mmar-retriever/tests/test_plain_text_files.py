"""Content-based discovery and retrieval for generic text files."""

import json
from pathlib import Path

import pytest

from mmar_retriever.corpus import build_corpus_index, find_documents
from mmar_retriever.corpus_store import CorpusStore
from mmar_retriever.index import search
from mmar_retriever.text_documents import extract_plain_text


@pytest.mark.parametrize(
    "encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32", "cp1251"]
)
def test_json_text_encodings(tmp_path: Path, encoding: str) -> None:
    path = tmp_path / "records.JSON"
    text = json.dumps(
        {"title": "Архив", "text": "Архив открыт в 1994 году."}, ensure_ascii=False
    )
    path.write_bytes(text.encode(encoding))
    assert extract_plain_text(path) == text
    assert find_documents(tmp_path) == [path]


def test_generic_files_build_search_and_rebuild(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    texts = {
        "records.json": json.dumps(
            [
                {"title": "Архив", "text": "Архивариус нашёл рукопись."},
                {"title": "Волан", "text": "Shuttlecock has sixteen feathers."},
            ],
            ensure_ascii=False,
            indent=2,
        ),
        "notes.md": "# Botany\n\nPhotosynthesis converts sunlight into energy.",
        "values.csv": "name,value\nHeliotrope,42",
        "settings.yaml": "observatory: Meridian",
        "report.xml": "<report>Equinox</report>",
        "README": "Solstice arrives in June.",
        "notes.custom": "Nebula is a cloud in space.",
    }
    for name, text in texts.items():
        (documents / name).write_text(text, encoding="utf-8")
    (documents / "payload.bin").write_bytes(b"printable prefix\x00binary suffix")
    (documents / "empty.json").write_text(" \n\t")
    (documents / "~$locked.json").write_text("Ignore this lock file")
    (documents / ".~lock.notes.md#").write_text("Ignore LibreOffice lock file")
    nested = documents / "nested"
    nested.mkdir()
    (nested / "child.json").write_text('{"text":"Nested document"}')
    assert {p.name for p in find_documents(documents)} == set(texts)
    assert "payload.bin" in caplog.text and "empty.json" in caplog.text
    store = CorpusStore(tmp_path / "indexes")
    corpus = store.create("mixed", str(documents), "en", background=False)
    assert store.list_corpora()[0]["files"] == sorted(texts)
    for query, filename in [
        ("Архивариус", "records.json"),
        ("Shuttlecock", "records.json"),
        ("Photosynthesis", "notes.md"),
        ("Heliotrope", "values.csv"),
        ("Meridian", "settings.yaml"),
        ("Equinox", "report.xml"),
        ("Solstice", "README"),
        ("Nebula", "notes.custom"),
    ]:
        hits = search(store.index(corpus), query)
        assert hits and hits[0].document_id == filename
    chunks = json.loads((store.index(corpus).parent / "chunks.json").read_text())
    json_text = "\n".join(
        c["text"] for c in chunks if c["document_id"] == "records.json"
    )
    assert '"title"' in json_text and '"text"' in json_text
    (documents / "records.json").write_text('{"text":"Replacementmarker"}')
    store.rebuild(corpus, background=False)
    assert (
        search(store.index(corpus), "Replacementmarker")[0].document_id
        == "records.json"
    )
    assert not search(store.index(corpus), "Архивариус")


@pytest.mark.parametrize(
    "data",
    [
        b"GIF89a" + b"printable binary data",
        b"PK\x03\x04" + b"archive contents",
        b"\x89PNG\r\n\x1a\n",
        b"readable text" * 1000 + b"\x00",
        b"text\x1b[31mcontrol characters",
        b"\x98",
    ],
)
def test_binary_files_are_skipped_or_rejected_when_explicit(
    tmp_path: Path, data: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "fake.json"
    source.write_bytes(data)
    assert find_documents(tmp_path) == []
    assert "fake.json" in caplog.text
    with pytest.raises(ValueError, match="fake.json"):
        build_corpus_index([source], tmp_path / "out")


def test_explicit_generic_file_and_statistics(tmp_path: Path) -> None:
    source = tmp_path / "plain.unknown"
    source.write_text("Unknownsuffix marker.")
    result = build_corpus_index([source], tmp_path / "index")
    assert result["plain_text_documents"] == 1
    assert result["txt_documents"] == 0
    assert search(result["index"], "Unknownsuffix")[0].document_id == source.name
