"""Build one MMAR index from image, DOCX, and plain-text documents."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

from mmar_retriever.docx_hybrid import extract_docx_hybrid_chunks
from mmar_retriever.image_ocr import IMAGE_EXTENSIONS, ImageOCR, extract_image_chunks
from mmar_retriever.index import IndexBuildResult, build_index, index_exists
from mmar_retriever.text_documents import (
    extract_plain_text,
    extract_text_document_chunks,
)

SPECIAL_FORMATS = IMAGE_EXTENSIONS | {".docx"}


def find_documents(document_dir: str | Path) -> list[Path]:
    """Find supported files directly inside a directory, excluding Office lock files."""
    directory = Path(document_dir)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    documents = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith(("~$", ".~lock.")):
            continue
        if path.suffix.lower() == ".pdf":
            logging.getLogger(__name__).warning(
                "Skipping unsupported PDF %s: export its pages as PNG images", path.name
            )
            continue
        if path.suffix.lower() not in SPECIAL_FORMATS:
            try:
                if not extract_plain_text(path):
                    raise ValueError("No extractable text")
            except (OSError, ValueError) as error:
                logging.getLogger(__name__).warning(
                    "Skipping file %s: %s", path.name, error
                )
                continue
        documents.append(path)
    return documents


def build_corpus_index(
    document_paths: Iterable[str | Path],
    output_dir: str | Path,
    *,
    chunk_size: int = 1200,
    overlap: int = 150,
    language: str = "cyrillic",
    target_size: int = 1000,
    progress: Callable[[int, int, str], None] | None = None,
) -> IndexBuildResult:
    """Combine OCR images, DOCX, and plain-text chunks into one index."""
    documents = [Path(path) for path in document_paths]
    if not documents:
        raise ValueError("At least one document is required")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    chunks_path = root / "chunks.json"
    index_path = root / "index"
    if index_exists(index_path):
        print(f"Index already exists: {index_path}")
        return {"index": str(index_path), "status": "already_exists"}

    all_chunks: list[dict[str, object]] = []
    image_documents = 0
    ocr_documents = 0
    txt_documents = 0
    plain_text_documents = 0
    docx_documents = 0
    ocr_images = 0
    image_ocr = ImageOCR(language)

    for position, document_path in enumerate(documents):
        if progress is not None:
            progress(position, len(documents), document_path.name)
        if not document_path.exists():
            raise FileNotFoundError(document_path)

        suffix = document_path.suffix.lower()
        if suffix == ".pdf":
            raise ValueError(
                f"PDF is not supported: {document_path.name}. Export its pages as PNG images."
            )
        if suffix == ".docx":
            chunks, image_count = extract_docx_hybrid_chunks(
                document_path,
                language=language,
                chunk_size=chunk_size,
                overlap=overlap,
                target_size=target_size,
                ocr=image_ocr,
            )
            docx_documents += 1
            ocr_images += image_count
            ocr_documents += image_count > 0
        elif suffix in IMAGE_EXTENSIONS:
            chunks = extract_image_chunks(
                document_path,
                target_size=target_size,
                ocr=image_ocr,
            )
            image_documents += 1
            ocr_documents += 1
            ocr_images += 1
        else:
            chunks = extract_text_document_chunks(
                document_path, chunk_size=chunk_size, overlap=overlap
            )
            plain_text_documents += 1
            txt_documents += suffix == ".txt"

        all_chunks.extend(chunks)
        if progress is not None:
            progress(position + 1, len(documents), "")

    chunks_path.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    result = build_index(chunks_path, index_path)
    result["documents"] = len(documents)
    result["text_documents"] = plain_text_documents + docx_documents
    result["image_documents"] = image_documents
    result["ocr_documents"] = ocr_documents
    result["ocr_images"] = ocr_images
    result["plain_text_documents"] = plain_text_documents
    result["txt_documents"] = txt_documents
    result["docx_documents"] = docx_documents
    result["prepared_chunks"] = len(all_chunks)
    return result


def build_corpus_from_directory(
    document_dir: str | Path,
    output_dir: str | Path,
    *,
    chunk_size: int = 1200,
    overlap: int = 150,
    language: str = "cyrillic",
    target_size: int = 1000,
    progress: Callable[[int, int, str], None] | None = None,
) -> IndexBuildResult:
    """Build one index from all image, DOCX, and plain-text files directly inside a directory."""
    documents = find_documents(document_dir)
    if not documents:
        raise ValueError(
            f"No images, DOCX, or readable text documents found in {document_dir}"
        )
    return build_corpus_index(
        documents,
        output_dir,
        chunk_size=chunk_size,
        overlap=overlap,
        language=language,
        target_size=target_size,
        progress=progress,
    )
