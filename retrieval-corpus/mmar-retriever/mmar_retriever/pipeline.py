"""Build a standalone image index with OCR."""

from __future__ import annotations

from pathlib import Path

from mmar_retriever.index import IndexBuildResult, build_index, index_exists
from mmar_retriever.rapidocr import build_ocr_proc_json, run_mmar_chunker


def build_ocr_index(
    image_path: str | Path,
    output_dir: str | Path,
    *,
    language: str = "cyrillic",
    target_size: int = 1000,
) -> IndexBuildResult:
    """Build RapidOCR -> mmar-chunker -> mmar-indexer image index."""
    root = Path(output_dir)
    proc_json_dir = root / "proc_json"
    chunks_dir = root / "chunks_json"
    index_path = root / "index"
    if index_exists(index_path):
        print(f"Index already exists: {index_path}")
        return {"index": str(index_path), "status": "already_exists"}
    proc_json_path = build_ocr_proc_json(
        image_path,
        proc_json_dir,
        language=language,
    )
    chunks_path = run_mmar_chunker(
        proc_json_dir,
        chunks_dir,
        target_size=target_size,
    )
    result = build_index(chunks_path, index_path)
    result["proc_json"] = str(proc_json_path)
    result["chunked_json"] = str(chunks_path)
    return result
