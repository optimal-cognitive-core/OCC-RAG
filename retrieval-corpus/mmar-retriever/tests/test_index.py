import json
from pathlib import Path

from mmar_retriever import build_index


def test_build_index_skips_existing_index(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.json"
    index_path = tmp_path / "index"
    chunks_path.write_text(
        json.dumps(
            [
                {
                    "text": "A small test chunk.",
                    "document_id": "test.txt",
                    "page_id": 1,
                    "chunk_id": 0,
                    "bbox": {
                        "x_left": 0.0,
                        "y_bottom": 0.0,
                        "x_right": 1.0,
                        "y_top": 1.0,
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    first = build_index(chunks_path, index_path)
    second = build_index(chunks_path, index_path)

    assert first["status"] == "built"
    assert second["status"] == "already_exists"
    assert second["index"] == str(index_path)
