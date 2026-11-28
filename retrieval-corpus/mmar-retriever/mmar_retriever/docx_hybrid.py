"""Combine native DOCX text with MMAR chunks of embedded-image OCR."""

from __future__ import annotations

import logging
import posixpath
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from mmar_retriever.image_ocr import ImageLine, ImageOCR, chunk_image_lines
from mmar_retriever.text_documents import _docx_body, _docx_content, _docx_element_units
from mmar_retriever.text_processing import TextUnit, clean_text, section_chunks

_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


def _images(element: ET.Element, namespace: str) -> Iterator[ET.Element]:
    if element.tag in (f"{namespace}del", f"{namespace}moveFrom"):
        return
    if element.tag == f"{_MC}AlternateContent":
        selected = element.find(f"{_MC}Choice")
        if selected is None:
            selected = element.find(f"{_MC}Fallback")
        if selected is not None:
            yield from _images(selected, namespace)
        return
    if element.tag in (f"{namespace}drawing", f"{namespace}pict"):
        yield element
        return
    for child in element:
        yield from _images(child, namespace)


def _references(image: ET.Element) -> Iterator[str]:
    for node in image.iter():
        local = node.tag.rsplit("}", 1)[-1]
        wanted = "embed" if local == "blip" else "id" if local == "imagedata" else None
        if wanted:
            for key, value in node.attrib.items():
                if key.rsplit("}", 1)[-1] == wanted:
                    yield value


def _relationships(archive: ZipFile) -> dict[str, str | None]:
    try:
        root = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
    except KeyError:
        return {}
    targets: dict[str, str | None] = {}
    for node in root:
        if not node.get("Type", "").endswith("/image"):
            continue
        if node.get("TargetMode") == "External":
            logging.getLogger(__name__).warning(
                "Skipping external DOCX image: %s", node.get("Id")
            )
            targets[node.get("Id", "")] = None
            continue
        target = unquote(node.get("Target", ""))
        target = posixpath.normpath(
            target.lstrip("/") if target.startswith("/") else "word/" + target
        )
        if target.startswith("../") or target == "..":
            raise ValueError("Invalid embedded image path in DOCX")
        targets[node.get("Id", "")] = target
    return targets


def _caption(elements: list[ET.Element], position: int, namespace: str) -> str:
    # Word captions may precede or follow the image. Never borrow across a heading.
    for index in (position + 1, position - 1):
        if not 0 <= index < len(elements):
            continue
        element = elements[index]
        style = element.find(f"{namespace}pPr/{namespace}pStyle")
        if style is not None and style.get(f"{namespace}val", "").lower().startswith(
            "caption"
        ):
            return clean_text(_docx_content(element, namespace))
    return ""


def extract_docx_hybrid_chunks(
    path: str | Path,
    *,
    language: str = "cyrillic",
    chunk_size: int = 1200,
    overlap: int = 150,
    target_size: int = 1000,
    ocr: ImageOCR | None = None,
) -> tuple[list[dict[str, object]], int]:
    """Return chunks in document order and count image occurrences with OCR text.

    DOCX has no stable page coordinates: page_id/bbox remain zero. Image-relative
    coordinates are explicitly labelled in OCR text. No linked resources are fetched.
    """
    if chunk_size < 100 or not 0 <= overlap < chunk_size or target_size < 1:
        raise ValueError("Invalid chunk size, overlap, or OCR target size")
    source = Path(path)
    body, namespace = _docx_body(source)
    elements = list(body)
    ocr = ocr or ImageOCR(language)
    cache: dict[bytes, list[ImageLine]] = {}
    pending: list[TextUnit] = []
    chunks: list[dict[str, object]] = []
    heading = ""
    ancestors: list[TextUnit] = []
    image_count = 0

    def flush() -> None:
        nonlocal pending
        if pending:
            chunks.extend(
                section_chunks(
                    pending, source.name, chunk_size=chunk_size, overlap=overlap
                )
            )
        pending = []

    with ZipFile(source) as archive:
        targets = _relationships(archive)
        for position, element in enumerate(elements):
            units = _docx_element_units(element, namespace)
            if units and not pending and chunks and ancestors:
                pending.extend(ancestors)
            for unit in units:
                if unit.heading:
                    heading = unit.text
                    level = unit.level if unit.level is not None else 1
                    while ancestors and (ancestors[-1].level or 0) >= level:
                        ancestors.pop()
                    ancestors.append(unit)
            pending.extend(units)
            for image in _images(element, namespace):
                description = next(
                    (
                        node.get("descr", "")
                        for node in image.iter()
                        if node.tag.endswith("}docPr")
                    ),
                    "",
                )
                caption = _caption(elements, position, namespace) or clean_text(
                    description
                )
                for reference in dict.fromkeys(_references(image)):
                    if reference not in targets:
                        raise ValueError(
                            f"Missing embedded image relationship in {source.name}: {reference}"
                        )
                    target = targets[reference]
                    if target is None:
                        continue
                    try:
                        data = archive.read(target)
                        digest = sha256(data).digest()
                        if digest not in cache:
                            cache[digest] = ocr.read(data)
                        lines = cache[digest]
                    except Exception as error:
                        raise ValueError(
                            f"Could not read image {target} in {source.name}: {error}"
                        ) from error
                    if not lines:
                        continue
                    flush()
                    context = "\n".join(
                        dict.fromkeys(s for s in (heading, caption) if s)
                    )
                    chunks.extend(
                        chunk_image_lines(
                            lines, source.name, context, target_size=target_size
                        )
                    )
                    image_count += 1
        flush()
    if not chunks:
        raise ValueError(f"Document has no extractable text: {source.name}")
    for i, chunk in enumerate(chunks):
        chunk["chunk_id"] = i
    return chunks, image_count
