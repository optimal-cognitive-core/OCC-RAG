"""Convert a JSONL chunk corpus to the JSON array required by mmar-indexer."""

from __future__ import annotations

import json
from pathlib import Path

_ZERO_BBOX = {
    "x_left": 0.0,
    "y_bottom": 0.0,
    "x_right": 0.0,
    "y_top": 0.0,
}


def _integer_or_default(value: object, default: int) -> int:
    if not isinstance(value, (int, float, str)):
        return default
    try:
        return int(value)
    except ValueError:
        return default


def prepare_jsonl_chunks(
    input_path: str | Path,
    output_path: str | Path,
    *,
    text_field: str = "text",
    document_id_field: str = "document_id",
    page_id_field: str = "page_id",
    chunk_id_field: str = "chunk_id",
    id_field: str = "id",
    bbox_field: str = "bbox",
) -> int:
    """Convert JSONL records into an MMAR JSON chunk array.

    Missing page IDs default to zero, missing chunk IDs use ``id`` and then the
    record position, missing document IDs use ``id`` and then the position, and
    missing bboxes are filled with zeros. This supports both canonical JSONL and
    legacy corpora with custom field names.
    """
    source = Path(input_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[dict[str, object]] = []

    with source.open(encoding="utf-8") as file:
        for position, line in enumerate(file):
            if not line.strip():
                continue
            row: object = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL record {position} is not an object")
            if text_field not in row:
                raise ValueError(
                    f"Missing text field {text_field!r} in record {position}"
                )

            fallback_id = row.get(id_field, position)
            text = row[text_field]
            document_id = row.get(document_id_field, fallback_id)
            page_id = row.get(page_id_field, 0)
            chunk_id = row.get(chunk_id_field, fallback_id)
            bbox = row.get(bbox_field, _ZERO_BBOX)

            chunks.append(
                {
                    "text": str(text),
                    "document_id": str(document_id),
                    "page_id": int(page_id),
                    "chunk_id": _integer_or_default(chunk_id, position),
                    "bbox": bbox,
                }
            )

    destination.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(chunks)
