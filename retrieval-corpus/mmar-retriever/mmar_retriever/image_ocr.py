"""Recognize embedded images and chunk their spatial text with MMAR."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from mmar_chunker import Block, Chunker, ChunkerConfig
from PIL import Image, ImageOps
from rapidocr import RapidOCR
from rapidocr.utils.output import RapidOCROutput
from rapidocr.utils.typings import ModelType, OCRVersion

from mmar_retriever.text_processing import ZERO_BBOX, clean_text

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


def _engine(language: str) -> RapidOCR:
    return RapidOCR(
        params={
            "Rec.lang_type": language,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    )


@dataclass(frozen=True)
class ImageLine:
    text: str
    left: float
    top: float
    right: float
    bottom: float


class ImageOCR:
    """Load one OCR engine lazily and reuse it for all images in a build."""

    def __init__(self, language: str) -> None:
        self.language = language
        self.engine: RapidOCR | None = None

    def read(self, data: bytes) -> list[ImageLine]:
        with Image.open(BytesIO(data)) as source:
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Export each image frame as a separate PNG file")
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            rgb = np.asarray(Image.alpha_composite(background, rgba).convert("RGB"))
        height, width = rgb.shape[:2]
        if self.engine is None:
            self.engine = _engine(self.language)
        result = self.engine(rgb[:, :, ::-1].copy())  # RapidOCR expects BGR arrays.
        if not isinstance(result, RapidOCROutput):
            raise TypeError(f"Expected full OCR output, got {type(result).__name__}")
        if result.txts is None or result.boxes is None:
            return []
        lines = []
        for text, box in zip(result.txts, result.boxes, strict=False):
            text = clean_text(str(text))
            if text:
                lines.append(
                    ImageLine(
                        text,
                        min(float(p[0]) for p in box) / width,
                        min(float(p[1]) for p in box) / height,
                        max(float(p[0]) for p in box) / width,
                        max(float(p[1]) for p in box) / height,
                    )
                )
        return sorted(lines, key=lambda line: (line.top, line.left))


def chunk_image_lines(
    lines: list[ImageLine], document_id: str, context: str, *, target_size: int = 1000
) -> list[dict[str, object]]:
    """Keep each figure separate, retain positions, and never split an OCR line.

    Coordinates refer to the image, not a DOCX page. They remain in the text so
    chart labels/columns are not mistaken for a single continuous paragraph.
    Small figures stay together; large images are split by MMAR at line boundaries.
    """
    if target_size < 1:
        raise ValueError("target_size must be positive")
    if not lines:
        return []
    texts = [
        f"[x={line.left:.2f}–{line.right:.2f}; y={line.top:.2f}–{line.bottom:.2f}] {line.text}"
        for line in lines
    ]
    size = sum(map(len, texts)) + len(texts) - 1
    # Avoid separating axis labels from values in ordinary small diagrams.
    target = max(target_size, min(size, 2 * target_size))
    blocks = [
        Block.model_validate(
            {
                "text": text,
                "document_id": document_id,
                "page_id": 0,
                "chunk_id": i,
                "bbox": ZERO_BBOX,
            }
        )
        for i, text in enumerate(texts)
    ]
    chunker = Chunker(
        ChunkerConfig.model_validate(
            {
                "target_size": target,
                "max_size": max(2 * target, max(map(len, texts))),
                "max_unit": max(map(len, texts)),
                "cut_costs": {
                    kind: float("inf")
                    for kind in ("sentence", "clause", "word", "char")
                },
            }
        )
    )
    prefix = clean_text(context)
    prefix += "\nImage text (relative x/y positions; origin at top left):\n"
    return [
        {**chunk.model_dump(exclude={"bboxes"}), "text": prefix + chunk.text}
        for chunk in chunker.chunk_records(blocks)
    ]


def chunk_page_lines(
    lines: list[ImageLine], document_id: str, page_id: int, target_size: int
) -> list[dict[str, object]]:
    blocks = [
        Block.model_validate(
            {
                "text": line.text,
                "document_id": document_id,
                "page_id": page_id,
                "chunk_id": i,
                "bbox": {
                    "x_left": line.left,
                    "y_bottom": 1 - line.bottom,
                    "x_right": line.right,
                    "y_top": 1 - line.top,
                },
            }
        )
        for i, line in enumerate(lines)
    ]
    if not blocks:
        return []
    chunker = Chunker(ChunkerConfig.model_validate({"target_size": target_size}))
    return [c.model_dump(exclude={"bboxes"}) for c in chunker.chunk_records(blocks)]


def extract_image_chunks(
    path: str | Path,
    *,
    language: str = "cyrillic",
    target_size: int = 1000,
    ocr: ImageOCR | None = None,
) -> list[dict[str, object]]:
    """Recognize a standalone image and chunk its text using spatial MMAR blocks."""
    if target_size < 1:
        raise ValueError("target_size must be positive")
    source = Path(path)
    ocr = ocr or ImageOCR(language)
    try:
        lines = ocr.read(source.read_bytes())
    except Exception as error:
        raise ValueError(f"Could not OCR image {source.name}: {error}") from error
    if not lines:
        raise ValueError(f"Image has no extractable text: {source.name}")
    return chunk_page_lines(lines, source.name, 1, target_size)
