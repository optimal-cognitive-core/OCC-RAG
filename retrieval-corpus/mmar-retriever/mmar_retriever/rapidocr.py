"""Convert RapidOCR output to MMAR blocks and run the PyPI MMAR chunker."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from mmar_retriever.image_ocr import ImageOCR


def build_ocr_proc_json(
    image_path: str | Path,
    output_dir: str | Path,
    *,
    language: str = "cyrillic",
) -> Path:
    """Run RapidOCR and write spatial MMAR source blocks for one image."""
    source = Path(image_path)
    lines = ImageOCR(language).read(source.read_bytes())
    if not lines:
        raise ValueError(f"Image has no extractable text: {source.name}")
    blocks = [
        {
            "text": line.text,
            "document_id": source.name,
            "page_id": 1,
            "chunk_id": i,
            "bbox": {
                "x_left": line.left,
                "y_bottom": 1 - line.bottom,
                "x_right": line.right,
                "y_top": 1 - line.top,
            },
        }
        for i, line in enumerate(lines)
    ]
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / f"{source.name}.json"
    output_path.write_text(
        json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path


def run_mmar_chunker(
    proc_json_dir: str | Path,
    chunks_dir: str | Path,
    *,
    target_size: int = 1000,
) -> Path:
    """Run the installed PyPI mmar-chunker and return its output JSON file."""
    destination = Path(chunks_dir)
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mmar_chunker",
            "--data",
            str(proc_json_dir),
            "--out",
            str(destination),
            "--target-size",
            str(target_size),
        ],
        check=True,
    )
    output_files = sorted(destination.glob("chunk_*.json"))
    if len(output_files) != 1:
        raise RuntimeError(f"Expected one chunk file, found: {output_files}")
    return output_files[0]
