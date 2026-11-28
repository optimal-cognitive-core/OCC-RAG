"""Hybrid DOCX extraction keeps native text and adds searchable image text."""

from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest
from mmar_chunker import Block, Chunk, Chunker
from PIL import Image
from rapidocr.utils.output import RapidOCROutput

from mmar_retriever import build_corpus_index, image_ocr, search
from mmar_retriever.docx_hybrid import extract_docx_hybrid_chunks
from mmar_retriever.image_ocr import ImageLine, ImageOCR, chunk_image_lines
from mmar_retriever.text_documents import extract_text_document_chunks

DRAWING = """<w:r><w:drawing xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
<wp:docPr id="1" name="Picture" descr="An embedded chart"/>
<a:blip r:embed="rId1"/></w:drawing></w:r>"""
PARAGRAPH = f"<w:p>{DRAWING}</w:p>"


def add_image(path: Path, *, external: bool = False) -> None:
    with ZipFile(path, "a") as archive:
        archive.writestr(
            "word/_rels/document.xml.rels",
            f"""<Relationships
xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
Target="{'https://example.invalid/image.png' if external else 'media/picture.png'}"
{'TargetMode="External"' if external else ''}/></Relationships>""",
        )
        archive.writestr("word/media/picture.png", b"image bytes for mocked OCR")


def fake_ocr() -> Mock:
    ocr = Mock(spec=ImageOCR)
    ocr.read.return_value = [ImageLine("Imageonlymarker 42", 0.1, 0.2, 0.6, 0.3)]
    return ocr


def test_hybrid_order_caption_cache_and_deleted_images(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "figures.docx"
    make_docx(
        path,
        f"""
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>First topic</w:t></w:r></w:p>
<w:p><w:r><w:t>Beforemarker native text.</w:t></w:r></w:p>
{PARAGRAPH}
<w:p><w:pPr><w:pStyle w:val="Caption"/></w:pPr><w:r><w:t>Chart caption</w:t></w:r></w:p>
<w:p><w:r><w:t>Aftermarker native text.</w:t></w:r></w:p>
<w:p><w:del>{DRAWING.replace('rId1','deleted')}</w:del></w:p>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Second topic</w:t></w:r></w:p>
{PARAGRAPH}""",
    )
    add_image(path)
    ocr = fake_ocr()
    chunks, count = extract_docx_hybrid_chunks(path, ocr=ocr)
    assert count == 2 and ocr.read.call_count == 1
    texts = [str(c["text"]) for c in chunks]
    figure = [t for t in texts if "Imageonlymarker" in t]
    assert len(figure) == 2
    assert "First topic" in figure[0] and "Chart caption" in figure[0]
    assert "Second topic" in figure[1] and "An embedded chart" in figure[1]
    joined = "\n".join(texts)
    assert (
        joined.index("Beforemarker")
        < joined.index("Imageonlymarker")
        < joined.index("Aftermarker")
    )
    assert [c["chunk_id"] for c in chunks] == list(range(len(chunks)))
    assert all(c["page_id"] == 0 and c["document_id"] == path.name for c in chunks)


def test_native_docx_does_not_start_ocr(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "native.docx"
    make_docx(path, "<w:p><w:r><w:t>Ordinary native text.</w:t></w:r></w:p>")
    ocr = fake_ocr()
    chunks, count = extract_docx_hybrid_chunks(path, ocr=ocr)
    assert (chunks, count) == (extract_text_document_chunks(path), 0)
    ocr.read.assert_not_called()


def test_image_only_docx_is_indexed_and_searchable(
    tmp_path: Path,
    make_docx: Callable[[Path, str], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "scan.docx"
    make_docx(path, PARAGRAPH)
    add_image(path)
    seen: list[str] = []

    def recognize(self: ImageOCR, data: bytes) -> list[ImageLine]:
        seen.append(self.language)
        return [ImageLine("Imageonlymarker 42", 0, 0, 1, 1)]

    monkeypatch.setattr(ImageOCR, "read", recognize)
    result = build_corpus_index([path], tmp_path / "output", language="en")
    assert (
        result["ocr_images"] == result["ocr_documents"] == result["docx_documents"] == 1
    )
    assert seen == ["en"]
    hits = search(result["index"], "Imageonlymarker")
    assert len(hits) == 1 and hits[0].document_id == path.name
    assert "42" in hits[0].text


def test_external_images_are_not_fetched(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "external.docx"
    make_docx(path, "<w:p><w:r><w:t>Local text.</w:t></w:r></w:p>" + PARAGRAPH)
    add_image(path, external=True)
    ocr = fake_ocr()
    chunks, count = extract_docx_hybrid_chunks(path, ocr=ocr)
    assert count == 0 and chunks[0]["text"] == "Local text."
    ocr.read.assert_not_called()


def test_image_failure_names_document_and_media(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "broken.docx"
    make_docx(path, PARAGRAPH)
    add_image(path)
    with pytest.raises(ValueError, match="picture.png.*broken.docx"):
        extract_docx_hybrid_chunks(path)


def test_empty_image_does_not_break_native_text(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "blank.docx"
    make_docx(path, "<w:p><w:r><w:t>Body.</w:t></w:r></w:p>" + PARAGRAPH)
    add_image(path)
    ocr = fake_ocr()
    ocr.read.return_value = []
    chunks, count = extract_docx_hybrid_chunks(path, ocr=ocr)
    assert count == 0 and chunks[0]["text"] == "Body."


def test_mmar_chunks_keep_whole_lines_and_repeat_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Chunker.chunk_records
    calls: list[int] = []

    def record(self: Chunker, blocks: list[Block]) -> list[Chunk]:
        calls.append(len(blocks))
        return original(self, blocks)

    monkeypatch.setattr(Chunker, "chunk_records", record)
    lines = [
        ImageLine(f"Label{i} has values. More details " + ("longword" * 60), 0, 0, 1, 1)
        for i in range(8)
    ]
    chunks = chunk_image_lines(lines, "figures.docx", "Topic\nCaption", target_size=200)
    assert calls == [8] and len(chunks) > 1
    assert all(str(c["text"]).startswith("Topic\nCaption\nImage text") for c in chunks)
    for line in lines:
        assert sum(line.text in str(c["text"]) for c in chunks) == 1


def test_ocr_composites_transparency_and_reuses_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picture = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
    picture.putpixel((1, 1), (255, 0, 0, 255))
    data = BytesIO()
    picture.save(data, format="PNG")
    output = RapidOCROutput(
        txts=("Detected",), boxes=np.array([[[0, 0], [2, 0], [2, 2], [0, 2]]])
    )
    engine = Mock(return_value=output)
    factory = Mock(return_value=engine)
    monkeypatch.setattr(image_ocr, "_engine", factory)
    ocr = ImageOCR("en")
    assert ocr.read(data.getvalue()) == [ImageLine("Detected", 0, 0, 1, 1)]
    ocr.read(data.getvalue())
    factory.assert_called_once_with("en")
    image = engine.call_args.args[0]
    assert image[0, 0].tolist() == [255, 255, 255]
    assert image[1, 1].tolist() == [0, 0, 255]
