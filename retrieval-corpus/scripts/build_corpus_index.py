"""Build a persistent BM25 index from a folder of image, DOCX, and plain-text documents."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from mmar_retriever.corpus_store import CorpusStore


def index_name(value: str) -> str:
    if not re.fullmatch(r"[\w-]+", value) or len(value.encode()) > 200:
        raise argparse.ArgumentTypeError(
            "Use an index name containing only letters, digits, underscores, or hyphens"
        )
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "document_dir",
        type=Path,
        help="Folder containing image, DOCX, and plain-text files (non-recursive)",
    )
    parser.add_argument(
        "--index_name",
        type=index_name,
        required=True,
        help="Index name; saved in indexes/<index_name>",
    )
    parser.add_argument(
        "--language",
        choices=("cyrillic", "en"),
        default="en",
        help="OCR language for image files and embedded DOCX images (default: en)",
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Rebuild an existing corpus index"
    )
    args = parser.parse_args()

    try:
        output = Path("indexes").resolve() / args.index_name
        if output.is_symlink():
            raise ValueError("The index folder must not be a symbolic link.")
        store = CorpusStore(output.parent, corpus_id=output.name)
        saved = {corpus["id"]: corpus for corpus in store.list_corpora()}
        if output.name in saved:
            corpus_id = output.name
            corpus = saved[corpus_id]
            if not args.rebuild:
                if not corpus["searchable"]:
                    raise ValueError(
                        "The corpus has no completed index. Use --rebuild to retry."
                    )
                print(
                    f"Corpus already exists: {output}. Use --rebuild to rebuild the index."
                )
                return
            source = args.document_dir.expanduser().resolve()
            if (
                corpus["source_dir"] != str(source)
                or corpus["language"] != args.language
            ):
                raise ValueError(
                    "Use the same document folder and OCR language as the existing "
                    "corpus, or choose a new --index_name."
                )
            store.rebuild(corpus_id, background=False)
            status = "rebuilt"
        else:
            if output.exists() and (not output.is_dir() or any(output.iterdir())):
                raise ValueError(
                    "The output folder is not a recognized corpus. "
                    "Choose a new --index_name."
                )
            corpus_id = store.create(
                output.name,
                str(args.document_dir),
                args.language,
                directory_name=output.name,
                background=False,
            )
            status = "built"
        row = next(c for c in store.list_corpora() if c["id"] == corpus_id)
        result = {
            "status": status,
            "index": str(store.index(corpus_id)),
            "prepared_chunks": row["chunk_count"],
            "corpus": str(output),
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
