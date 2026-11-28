"""Plain-text questions must not be interpreted as Tantivy query syntax."""

import json
from pathlib import Path

import pytest

from mmar_retriever import build_index, search


@pytest.fixture
def index_path(tmp_path: Path) -> Path:
    records = [
        ("nebula.pdf", "Nebula telescope наблюдение туманности"),
        ("logic.pdf", "AND OR NOT"),
        ('<source>&".pdf', '<script>alert("test")</script>'),
    ]
    chunks = [
        {
            "text": text,
            "document_id": name,
            "page_id": 7,
            "chunk_id": position,
            "bbox": {"x_left": 0, "y_bottom": 0, "x_right": 0, "y_top": 0},
        }
        for position, (name, text) in enumerate(records)
    ]
    source = tmp_path / "chunks.json"
    source.write_text(json.dumps(chunks), encoding="utf-8")
    index = tmp_path / "index"
    build_index(source, index)
    return index


@pytest.mark.parametrize(
    "question",
    [
        "Вопрос: nebula",
        'Что значит "nebula?',
        '"nebula"',
        "«наблюдение туманности»?",
        "nebula (",
        "[nebula] {telescope}",
        r"nebula\telescope",
        "+nebula -telescope!",
        "nebula/telescope: туманности?",
        '"telescope nebula"',
        "nebula^2~*",
        "text:nebula",
    ],
)
def test_search_punctuation_is_plain_text(index_path: Path, question: str) -> None:
    hits = search(index_path, question)
    assert [hit.document_id for hit in hits] == ["nebula.pdf"]


@pytest.mark.parametrize("question", ["", " \n\t", '*:* () [] {} : \\"!?', "—…«»"])
def test_search_without_words_returns_no_hits(index_path: Path, question: str) -> None:
    assert search(index_path, question) == []


@pytest.mark.parametrize("question", ["AND", "OR", "NOT"])
def test_search_operators_are_literal_words(index_path: Path, question: str) -> None:
    assert [hit.document_id for hit in search(index_path, question)] == ["logic.pdf"]
