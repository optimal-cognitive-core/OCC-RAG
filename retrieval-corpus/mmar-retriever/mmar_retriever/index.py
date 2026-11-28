"""Build and search persistent BM25 indexes with mmar-indexer."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from mmar_indexer import Chunk, Index


class IndexBuildResult(TypedDict):
    index: str
    status: Literal["already_exists", "built"]
    chunks: NotRequired[str]
    prepared_chunks: NotRequired[int]
    documents: NotRequired[int]
    text_documents: NotRequired[int]
    image_documents: NotRequired[int]
    ocr_documents: NotRequired[int]
    ocr_images: NotRequired[int]
    plain_text_documents: NotRequired[int]
    txt_documents: NotRequired[int]
    docx_documents: NotRequired[int]
    extracted_blocks: NotRequired[int]
    text_chunks: NotRequired[int]
    proc_json: NotRequired[str]
    chunked_json: NotRequired[str]


def index_exists(index_path: str | Path) -> bool:
    """Return whether a non-empty index directory already exists."""
    destination = Path(index_path)
    return destination.is_dir() and any(destination.iterdir())


def build_index(chunks_path: str | Path, index_path: str | Path) -> IndexBuildResult:
    """Build an mmar-indexer index from a JSON array of MMAR chunks."""
    destination = Path(index_path)
    if destination.exists() and not destination.is_dir():
        raise FileExistsError(f"Index path is not a directory: {destination}")
    if index_exists(destination):
        message = f"Index already exists: {destination}"
        print(message)
        return {
            "chunks": str(chunks_path),
            "index": str(destination),
            "status": "already_exists",
        }

    index = Index.build(chunks_path, destination)
    return {
        "chunks": str(chunks_path),
        "index": str(index.directory),
        "status": "built",
    }


def search(index_path: str | Path, question: str, *, limit: int = 5) -> list[Chunk]:
    """Search an MMAR BM25 index using a plain-text question.

    Punctuation separates words, matching the indexer's simple tokenizer.
    Quote each word separately so query operators such as AND/OR are literal
    terms without turning the whole question into an exact phrase query.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    words = re.findall(r"[^\W_]+", question)
    if not words:
        return []
    query = " ".join(f'"{word}"' for word in words)
    return Index.open(index_path).query(query, limit=limit)
