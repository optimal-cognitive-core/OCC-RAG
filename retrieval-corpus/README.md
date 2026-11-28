# retrieval-corpus

Build a local search index from images, DOCX, and plain-text documents, then ask
questions with **OCC-RAG-2B-GGUF** and get answers with sources.
Multilingual documents and questions are supported.

```text
Documents → Text extraction / OCR → Chunks → BM25 index
Question  → Relevant chunks from the index → OCC-RAG-2B → Answer with sources
```

Build once and reuse the index for questions; rebuild after changing documents.
The service only opens existing indexes.

Downloadable example corpora cover `literature`, `sports`, `medicine`, and mixed
topics (`mixed`), using English Wikipedia content in PNG, DOCX, and TXT formats.

## Installation

The browser service is intended for local, single-user use and has no user
authentication.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
cd retrieval-corpus
uv sync --locked --no-dev --python 3.12
```

Dependencies are pinned in `uv.lock` and installed in this folder's `.venv/`,
separately from the main OCC-RAG examples. The root `requirements.txt` is not
needed for this project. Run all commands from the `retrieval-corpus` folder;
`uv run --no-sync` uses this environment unchanged.

Install **llama.cpp** using its [installation guide](https://github.com/ggml-org/llama.cpp#quick-start)
or [prebuilt releases](https://github.com/ggml-org/llama.cpp/releases).
Choose a build for your OS and hardware. Keep its bundled libraries together
and add `llama-server` (`llama-server.exe` on Windows) to `PATH`.
GPU builds also need compatible drivers/runtime; see the
[build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

```bash
llama-server --version
```

The default [**OCC-RAG-2B-Q4_K_M.gguf** model](https://huggingface.co/occ-ai/OCC-RAG-2B-GGUF)
and required OCR weights download
on first use and are cached locally. Initial downloads need internet access.
Building an index needs neither llama.cpp nor the answer model.

## Example: build indexes and ask questions

Download the example data into `data/` (internet access required):

```bash
uv run --no-sync python scripts/download_example_data.py
```

The download preserves the four corpus folders. Downloaded files are ignored by
Git. The destination must be new or empty; use `--output-dir` for another copy.
Skip this step when using your own documents.

Build the example indexes:

```bash
uv run --no-sync python scripts/build_corpus_index.py data/mixed --index_name mixed
uv run --no-sync python scripts/build_corpus_index.py data/literature --index_name literature
uv run --no-sync python scripts/build_corpus_index.py data/sports --index_name sports
uv run --no-sync python scripts/build_corpus_index.py data/medicine --index_name medicine
```

Start the service:

```bash
uv run --no-sync python scripts/service-occ-2b.py
```

Open <http://127.0.0.1:8000>, select a corpus (`mixed`, `literature`, `sports`, or
`medicine`), and choose a suggested question or write your own. The application
starts llama-server on the first question and stops it when the service exits.

![OCC-RAG service interface](docs/images/service.png)

Use `--gpu-layers 0` for CPU inference (default: `auto`). If llama-server is not
in `PATH`, pass `--llama-server "/path/to/llama-server"` (Windows:
`--llama-server "C:\tools\llama.cpp\llama-server.exe"`).
See `--help` for all options, including `--indexes-dir`, `--port`, and model settings.

## Use your own documents

Supported inputs can be mixed in one folder:

- **Images:** PNG, JPEG, WebP, and BMP, processed with OCR.
- **DOCX:** native text and OCR of embedded images.
- **Text files:** TXT, JSON, Markdown, CSV, and other readable text files.

Export each page as a separate PNG before indexing.

Create a folder such as `data/my_corpus` and put your documents directly inside it
(subfolders are not scanned). Then build its index:

```bash
uv run --no-sync python scripts/build_corpus_index.py data/my_corpus --index_name my_corpus
```

The path points to your document folder and can be absolute, including outside
the repository. `--index_name` sets the subfolder name in `indexes/`, where the
service discovers the index automatically.

Once the build finishes, start the service:

```bash
uv run --no-sync python scripts/service-occ-2b.py
```

Open <http://127.0.0.1:8000>, select `my_corpus` from the corpus dropdown, and enter
your question. If the service is already open, reload the page to see the new corpus.

The output folder may be new or empty; an existing valid index is kept unless
`--rebuild` is passed. Unrecognized non-empty output folders are rejected.

After changing documents or replacing PDFs with images, rebuild using the same
source folder and index name:

```bash
uv run --no-sync python scripts/build_corpus_index.py data/my_corpus --index_name my_corpus --rebuild
```

Rebuilds retain previous versions. To remove them, first stop services and any
other processes using or building the index; cleanup cannot detect active readers.
It preserves the active version listed in `corpus.json`.

```bash
uv run --no-sync python scripts/cleanup_corpus_versions.py indexes/my_corpus --dry-run
uv run --no-sync python scripts/cleanup_corpus_versions.py indexes/my_corpus
```

## Troubleshooting

- **Model download fails:** check your internet connection and the availability
  of the model on Hugging Face, then retry.
- **llama-server is missing:** check `llama-server --version` or provide its
  full path with `--llama-server`.
- **GPU startup fails:** check the build and drivers using the installation
  links above, or use a CPU-compatible build with `--gpu-layers 0`.
- **Context limit exceeded:** reduce the number of passages or `--max-new-tokens`,
  or increase `--context-size` if memory allows.

## Development

```bash
uv sync --locked --python 3.12
uv run --no-sync python -m pytest -q
uv run --no-sync ruff check .
uv run --no-sync black --check .
uv run --no-sync python -m mypy
```

The UI regression test requires Node.js and is skipped without it.
