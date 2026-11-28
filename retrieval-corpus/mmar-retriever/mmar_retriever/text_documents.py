"""Extract plain-text files and DOCX text without office software or model dependencies."""

from __future__ import annotations

import codecs
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from mmar_retriever.text_processing import (
    Table,
    TextUnit,
    clean_text,
    section_chunks,
    text_units,
)

_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_STRICT_WORD = "{http://purl.oclc.org/ooxml/wordprocessingml/main}"


_BINARY_SIGNATURES = (
    b"%PDF-",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"PK\x07\x08",
    b"\x89PNG",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"II*\x00",
    b"MM\x00*",
    b"RIFF",
    b"\x1f\x8b",
    b"BZh",
    b"\xfd7zXZ\x00",
    b"7z\xbc\xaf\x27\x1c",
    b"Rar!",
    b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
    b"\x7fELF",
    b"SQLite format 3\x00",
)


def extract_plain_text(path: str | Path) -> str:
    """Read text regardless of suffix; reject binary signatures and control bytes.

    Supports UTF-8, BOM-marked UTF-16/32, and Windows-1251. Structured
    formats such as JSON are read literally, without interpreting their fields.
    """
    source = Path(path)
    data = source.read_bytes()
    if data.startswith(_BINARY_SIGNATURES):
        raise ValueError(f"Binary file is not supported as plain text: {source.name}")
    try:
        if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            text = data.decode("utf-32")
        elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            text = data.decode("utf-16")
        else:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1251")
    except UnicodeError as error:
        raise ValueError(
            f"Unsupported text encoding or binary file: {source.name}"
        ) from error
    if any(
        (ord(char) < 32 and char not in "\t\n\r\f") or 127 <= ord(char) < 160
        for char in text
    ):
        raise ValueError(f"Binary or unsupported control characters: {source.name}")
    return clean_text(text)


def extract_txt_text(path: str | Path) -> str:
    """Compatibility wrapper for the original TXT reader."""
    return extract_plain_text(path)


def _docx_body(path: str | Path) -> tuple[ET.Element, str]:
    source = Path(path)
    try:
        with ZipFile(source) as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
    except (BadZipFile, KeyError, ET.ParseError) as error:
        raise ValueError(f"Invalid DOCX document: {source.name}") from error
    namespace = _STRICT_WORD if root.tag.startswith(_STRICT_WORD) else _WORD
    body = root.find(f"{namespace}body")
    if body is None:
        raise ValueError(f"DOCX has no document body: {source.name}")

    return body, namespace


def _docx_content(element: ET.Element, namespace: str) -> str:
    if element.tag in (f"{namespace}del", f"{namespace}moveFrom"):
        return ""
    if element.tag == f"{namespace}t":
        return element.text or ""
    if element.tag in (f"{namespace}br", f"{namespace}cr"):
        return "\n"
    if element.tag == f"{namespace}tab":
        return "\t"
    text = "".join(_docx_content(child, namespace) for child in element)
    if element.tag in (f"{namespace}p", f"{namespace}tr"):
        return text + "\n"
    if element.tag == f"{namespace}tc":
        return text.rstrip("\n") + "\t"
    return text


def extract_docx_text(path: str | Path) -> str:
    """Read cleaned body paragraphs and table cells in document order."""
    body, namespace = _docx_body(path)
    return clean_text(_docx_content(body, namespace))


def _docx_table(element: ET.Element, namespace: str) -> Table:
    rows: list[list[str]] = []
    header_count = 0
    previous: list[str] = []
    for tr in element.findall(f"{namespace}tr"):
        row: list[str] = []
        for cell in tr.findall(f"{namespace}tc"):
            span = cell.find(f"{namespace}tcPr/{namespace}gridSpan")
            width = int(span.get(f"{namespace}val", "1")) if span is not None else 1
            merge = cell.find(f"{namespace}tcPr/{namespace}vMerge")
            text = " ".join(clean_text(_docx_content(cell, namespace)).split())
            if (
                merge is not None
                and merge.get(f"{namespace}val") != "restart"
                and len(previous) > len(row)
            ):
                text = previous[len(row)]
            row.extend([text] * max(1, width))
        if not row:
            continue
        if (
            tr.find(f"{namespace}trPr/{namespace}tblHeader") is not None
            and len(rows) == header_count
        ):
            header_count += 1
        rows.append(row)
        previous = row
    if header_count == len(rows):
        header_count = 0
    width = max(map(len, rows), default=0)
    rows = [row + [""] * (width - len(row)) for row in rows]
    # Without explicit header markup, use a textual first row only when data
    # follows. A one-row key/value table must not disappear as a header.
    if (
        not header_count
        and len(rows) > 1
        and all(re.search(r"[^\W\d_]", c) for c in rows[0])
    ):
        header_count = 1
    headers = [
        " / ".join(dict.fromkeys(row[i] for row in rows[:header_count] if row[i]))
        or f"Column {i + 1}"
        for i in range(width)
    ]
    return Table(headers, rows[header_count:])


def _docx_element_units(element: ET.Element, namespace: str) -> list[TextUnit]:
    if element.tag == f"{namespace}tbl":
        table = _docx_table(element, namespace)
        return [TextUnit("", table=table)] if table.rows else []
    style = element.find(f"{namespace}pPr/{namespace}pStyle")
    name = style.get(f"{namespace}val", "").lower() if style is not None else ""
    outline = element.find(f"{namespace}pPr/{namespace}outlineLvl")
    explicit = outline.get(f"{namespace}val", "9") if outline is not None else "9"
    match = re.fullmatch(r"heading\s*(\d+)", name)
    level = (
        int(explicit) + 1
        if explicit in set("012345678")
        else int(match[1]) if match else 0 if name == "title" else 1
    )
    heading = (
        name.startswith("heading")
        or name in ("title", "subtitle")
        or explicit in set("012345678")
    )
    units = text_units(_docx_content(element, namespace), heading=heading)
    numbering = element.find(f"{namespace}pPr/{namespace}numPr")
    for unit in units:
        if heading:
            unit.level = level
        elif numbering is not None or name.startswith("list"):
            indent = (
                numbering.find(f"{namespace}ilvl") if numbering is not None else None
            )
            unit.list_level = (
                int(indent.get(f"{namespace}val", "0")) if indent is not None else 0
            )
            unit.heading = False
            unit.level = None
    return units


def _docx_units(path: Path) -> list[TextUnit]:
    body, namespace = _docx_body(path)
    return [
        unit for element in body for unit in _docx_element_units(element, namespace)
    ]


def extract_text_document_chunks(
    path: str | Path, *, chunk_size: int = 1200, overlap: int = 150
) -> list[dict[str, object]]:
    """Create section chunks; page 0 and zero bbox mean unavailable."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    source = Path(path)
    if source.suffix.lower() == ".docx":
        units = _docx_units(source)
    else:
        units = text_units(extract_plain_text(source))
    if not units:
        raise ValueError(f"Document has no extractable text: {source.name}")
    return section_chunks(units, source.name, chunk_size=chunk_size, overlap=overlap)
