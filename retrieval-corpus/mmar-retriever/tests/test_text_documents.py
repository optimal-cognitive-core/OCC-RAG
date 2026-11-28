from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from mmar_retriever import (
    build_corpus_from_directory,
    find_documents,
    search,
)
from mmar_retriever.image_ocr import ImageLine, ImageOCR
from mmar_retriever.text_documents import (
    extract_docx_text,
    extract_text_document_chunks,
    extract_txt_text,
)


@pytest.mark.parametrize(
    "encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32", "cp1251"]
)
def test_txt_encodings(tmp_path: Path, encoding: str) -> None:
    path = tmp_path / "Russian.TXT"
    path.write_bytes("Русский текст\r\nВторая строка".encode(encoding))
    assert extract_txt_text(path) == "Русский текст\nВторая строка"


def test_docx_paragraphs_tables_links_and_deleted_text(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "table.docx"
    make_docx(
        path,
        """
<w:p><w:r><w:t>Начало</w:t></w:r><w:hyperlink><w:r><w:t> ссылки</w:t></w:r></w:hyperlink></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Показатель</w:t></w:r></w:p></w:tc>
<w:tc><w:p><w:r><w:t>42</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
<w:p><w:del><w:r><w:t>УДАЛЕНО</w:t></w:r></w:del><w:r><w:t>Конец</w:t><w:br/><w:t>Строка</w:t></w:r></w:p>""",
    )
    text = extract_docx_text(path)
    assert "Начало ссылки" in text
    assert "Показатель\t42" in text
    assert text.index("Начало") < text.index("Показатель") < text.index("Конец")
    assert "Конец\nСтрока" in text
    assert "УДАЛЕНО" not in text


def test_text_chunks_overlap_and_preserve_full_content(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    words = ["Начало", *(f"документ{n}" for n in range(200)), "Конец"]
    text = " ".join(words)
    path.write_text(text)
    chunks = extract_text_document_chunks(path, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    recovered: list[str] = []
    for chunk in chunks:
        tokens = str(chunk["text"]).split()
        assert len(str(chunk["text"])) <= 120
        start = words.index(tokens[0])
        assert tokens == words[start : start + len(tokens)]
        recovered.extend(token for token in tokens if token not in recovered)
    assert recovered == words
    assert all(c["page_id"] == 0 and c["document_id"] == path.name for c in chunks)


@pytest.mark.parametrize("kind", ["empty-txt", "empty-docx", "invalid-docx"])
def test_empty_or_invalid_document_is_reported(
    tmp_path: Path, kind: str, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / ("broken.txt" if kind == "empty-txt" else "broken.docx")
    if kind == "empty-docx":
        make_docx(path, "<w:p/>")
    else:
        path.write_bytes(b" " if kind == "empty-txt" else b"not a Word file")
    with pytest.raises(ValueError, match=path.name):
        extract_text_document_chunks(path)


def test_mixed_corpus_search_and_discovery(
    tmp_path: Path,
    make_docx: Callable[[Path, str], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    Image.new("RGB", (100, 50), "white").save(documents / "guide.PNG")
    monkeypatch.setattr(
        ImageOCR,
        "read",
        lambda self, data: [ImageLine("Astronomymarker nebula", 0, 0, 1, 1)],
    )
    (documents / "old.pdf").write_bytes(b"%PDF-1.7")
    (documents / "guide.TXT").write_text("Семейныйкодекс условия брака")
    make_docx(
        documents / "guide.DOCX",
        "<w:p><w:r><w:t>Землетрясение укрытие</w:t></w:r></w:p>",
    )
    (documents / "~$guide.docx").write_bytes(b"Office lock file")
    (documents / "legacy.doc").write_bytes(
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 32
    )
    (documents / "subdirectory").mkdir()
    (documents / "subdirectory" / "nested.txt").write_text("ignored")
    assert len(find_documents(documents)) == 3
    output = tmp_path / "out"
    result = build_corpus_from_directory(documents, output)
    assert result["documents"] == 3
    assert result["txt_documents"] == result["docx_documents"] == 1
    assert result["ocr_documents"] == result["image_documents"] == 1
    assert result["text_documents"] == 2
    for query, name in [
        ("Astronomymarker", "guide.PNG"),
        ("Семейныйкодекс", "guide.TXT"),
        ("Землетрясение", "guide.DOCX"),
    ]:
        hits = search(output / "index", query)
        assert [hit.document_id for hit in hits] == [name]


def test_docx_heading_styles_separate_sections(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "sections.docx"
    make_docx(
        path,
        """
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>First mixed-case title</w:t></w:r></w:p>
<w:p><w:r><w:t>Alpha details about the first subject.</w:t></w:r></w:p>
<w:p><w:pPr><w:outlineLvl w:val="1"/></w:pPr><w:r><w:t>Second mixed-case title</w:t></w:r></w:p>
<w:p><w:r><w:t>Beta details about the second subject.</w:t></w:r></w:p>""",
    )
    chunks = extract_text_document_chunks(path)
    assert len(chunks) == 2
    assert str(chunks[0]["text"]).startswith("First mixed-case title\n\n")
    assert "Beta" not in str(chunks[0]["text"])
    assert str(chunks[1]["text"]).startswith(
        "First mixed-case title\nSecond mixed-case title\n\n"
    )
