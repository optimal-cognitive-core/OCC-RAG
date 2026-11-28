import json
from pathlib import Path

from mmar_retriever import prepare_jsonl_chunks


def test_prepare_jsonl_chunks_supports_custom_fields(tmp_path: Path) -> None:
    source = tmp_path / "corpus.jsonl"
    destination = tmp_path / "chunks.json"
    source.write_text(
        json.dumps(
            {
                "body": "A chunk.",
                "record_id": "doc-1",
                "page": 4,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    count = prepare_jsonl_chunks(
        source,
        destination,
        text_field="body",
        document_id_field="record_id",
        page_id_field="page",
        id_field="record_id",
    )
    result = json.loads(destination.read_text(encoding="utf-8"))

    assert count == 1
    assert result[0]["text"] == "A chunk."
    assert result[0]["document_id"] == "doc-1"
    assert result[0]["page_id"] == 4
    assert result[0]["chunk_id"] == 0
