"""Start the OCC-RAG-2B browser service for already built indexes."""

from __future__ import annotations

import argparse
from pathlib import Path

from mmar_retriever.corpus_service import serve_corpus_app
from mmar_retriever.occ_model import DEFAULT_FILE, DEFAULT_REPO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indexes-dir",
        type=Path,
        help="Folder containing saved indexes (default: repository indexes/)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--model", default=DEFAULT_REPO, help="HF model repository or local model file"
    )
    parser.add_argument(
        "--model-file", default=DEFAULT_FILE, help="Model filename in the HF repository"
    )
    parser.add_argument("--llama-server", help="Path to the llama-server executable")
    parser.add_argument("--context-size", type=int, default=16384)
    parser.add_argument(
        "--gpu-layers", default="auto", help="auto, all, or a layer count (0 for CPU)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    try:
        serve_corpus_app(
            indexes_dir=args.indexes_dir,
            host=args.host,
            port=args.port,
            model_path=args.model,
            max_new_tokens=args.max_new_tokens,
            model_file=args.model_file,
            llama_server=args.llama_server,
            context_size=args.context_size,
            gpu_layers=args.gpu_layers,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
