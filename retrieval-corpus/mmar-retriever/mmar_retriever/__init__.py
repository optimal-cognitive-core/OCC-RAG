"""Simple document preparation and retrieval with mmar-indexer."""

from mmar_retriever.corpus import (
    build_corpus_from_directory,
    build_corpus_index,
    find_documents,
)
from mmar_retriever.image_ocr import extract_image_chunks
from mmar_retriever.index import build_index, index_exists, search
from mmar_retriever.jsonl import prepare_jsonl_chunks
from mmar_retriever.pipeline import build_ocr_index
from mmar_retriever.rapidocr import build_ocr_proc_json, run_mmar_chunker

__all__ = [
    "extract_image_chunks",
    "build_corpus_from_directory",
    "build_corpus_index",
    "find_documents",
    "build_index",
    "index_exists",
    "search",
    "prepare_jsonl_chunks",
    "build_ocr_index",
    "build_ocr_proc_json",
    "run_mmar_chunker",
]
