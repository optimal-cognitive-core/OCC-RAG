"""Image decoding, spatial OCR chunking, and reusable image indexes."""

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from rapidocr.utils.output import RapidOCROutput

from mmar_retriever import build_corpus_index, build_ocr_index, find_documents, search
from mmar_retriever.image_ocr import ImageLine, ImageOCR, extract_image_chunks


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP", "BMP"])
@pytest.mark.parametrize("mode", ["RGB", "L", "P"])
def test_decoding_normalizes_image_modes(format: str, mode: str) -> None:
    picture = Image.new("RGB", (20, 10), "white").convert(mode)
    if format == "JPEG" and mode == "P":
        picture = picture.convert("RGB")
    data = BytesIO()
    picture.save(data, format=format)
    engine = Mock(
        return_value=RapidOCROutput(
            txts=("Text\u00admarker",),
            boxes=np.array([[[2, 1], [18, 1], [18, 9], [2, 9]]]),
        )
    )
    ocr = ImageOCR("en")
    ocr.engine = engine
    assert ocr.read(data.getvalue()) == [ImageLine("Textmarker", 0.1, 0.1, 0.9, 0.9)]
    pixels = engine.call_args.args[0]
    assert pixels.shape == (10, 20, 3)
    assert pixels.dtype == np.uint8
    assert pixels.flags.c_contiguous


def test_exif_rotation_is_applied_before_ocr() -> None:
    picture = Image.new("RGB", (20, 10), "white")
    exif = Image.Exif()
    exif[274] = 6
    data = BytesIO()
    picture.save(data, format="JPEG", exif=exif)
    engine = Mock(return_value=RapidOCROutput())
    ocr = ImageOCR("en")
    ocr.engine = engine
    assert ocr.read(data.getvalue()) == []
    assert engine.call_args.args[0].shape == (20, 10, 3)


def test_animated_image_is_not_silently_truncated() -> None:
    data = BytesIO()
    first = Image.new("RGB", (20, 10), "white")
    second = Image.new("RGB", (20, 10), "black")
    first.save(data, format="PNG", save_all=True, append_images=[second])
    with pytest.raises(ValueError, match="each image frame"):
        ImageOCR("en").read(data.getvalue())


def test_empty_and_invalid_images_name_source(tmp_path: Path) -> None:
    path = tmp_path / "scan.png"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Could not OCR image scan.png"):
        extract_image_chunks(path)
    ocr = Mock(spec=ImageOCR)
    ocr.read.return_value = []
    with pytest.raises(ValueError, match="no extractable text: scan.png"):
        extract_image_chunks(path, ocr=ocr)


def test_image_text_is_chunked_and_searchable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "scan.PNG"
    Image.new("RGB", (200, 100), "white").save(path)
    lines = [
        ImageLine("Archive opened in 1994.", 0.1, 0.1, 0.9, 0.2),
        ImageLine("Visitors can explore the collection.", 0.1, 0.3, 0.9, 0.4),
    ]
    monkeypatch.setattr(ImageOCR, "read", lambda self, data: lines)
    assert find_documents(tmp_path) == [path]
    chunks = extract_image_chunks(path)
    assert all(c["document_id"] == path.name and c["page_id"] == 1 for c in chunks)
    assert all("Image text" not in str(c["text"]) for c in chunks)
    assert all(line.text in "\n".join(str(c["text"]) for c in chunks) for line in lines)
    result = build_corpus_index([path], tmp_path / "corpus", language="en")
    assert result["image_documents"] == result["ocr_documents"] == 1
    assert search(result["index"], "Archive")[0].document_id == path.name
    assert "1994" in search(result["index"], "Archive")[0].text
    standalone = build_ocr_index(path, tmp_path / "standalone", language="en")
    blocks = json.loads(Path(standalone["proc_json"]).read_text())
    assert blocks[0]["bbox"]["y_bottom"] == 0.8
    assert search(standalone["index"], "Archive")
    path.unlink()
    assert build_ocr_index(path, tmp_path / "standalone")["status"] == "already_exists"


def test_pdf_is_skipped_and_explicit_build_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "old.pdf"
    path.write_bytes(b"looks like plain text")
    assert find_documents(tmp_path) == []
    with pytest.raises(ValueError, match="PDF is not supported"):
        build_corpus_index([path], tmp_path / "out")
