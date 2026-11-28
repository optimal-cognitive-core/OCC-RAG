"""HTTP interface for OCC answers over existing document indexes."""

from __future__ import annotations

import json
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from urllib.parse import parse_qs, urlparse

from mmar_retriever.answer_jobs import AnswerBusyError, AnswerJobs
from mmar_retriever.existing_indexes import ExistingIndexes
from mmar_retriever.index import search
from mmar_retriever.occ import Answerer
from mmar_retriever.occ_model import DEFAULT_FILE, DEFAULT_REPO, OCCAnswerer


def create_corpus_server(
    *,
    indexes_dir: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    answerer: Answerer | None = None,
    model_label: str = "OCC-RAG-2B",
) -> ThreadingHTTPServer:
    store = ExistingIndexes(
        indexes_dir
        if indexes_dir is not None
        else Path(__file__).resolve().parents[2] / "indexes"
    )
    model = answerer if answerer is not None else OCCAnswerer()
    jobs = AnswerJobs(model)
    token = token_urlsafe(32)
    page = Path(__file__).with_name("corpora.html").read_text(encoding="utf-8")
    page = page.replace("__REQUEST_TOKEN__", token)
    page = page.replace("__MODEL_LABEL__", escape(model_label))

    class Handler(BaseHTTPRequestHandler):
        def _send(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, data: object, status: int = 200) -> None:
            self._send(
                json.dumps(data, ensure_ascii=False).encode(),
                "application/json; charset=utf-8",
                status,
            )

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/":
                self._send(page.encode(), "text/html; charset=utf-8")
            elif path in ("/api/answer", "/api/answer/active"):
                if not compare_digest(self.headers.get("X-Corpus-Token", ""), token):
                    self._json({"error": "Refresh the page and try again."}, 403)
                    return
                if path == "/api/answer/active":
                    self._json({"job": jobs.active()})
                    return
                job_id = parse_qs(urlparse(self.path).query).get("id", [""])[0]
                try:
                    self._json(jobs.get(job_id))
                except KeyError:
                    self._json(
                        {
                            "error": "Answer request expired or the service restarted. Please ask again."
                        },
                        404,
                    )
            elif path == "/api/corpora":
                self._json({"corpora": store.list_corpora()})
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path not in (
                "/api/search",
                "/api/answer/cancel",
                "/api/answer",
            ):
                self.send_error(404)
                return
            if not compare_digest(self.headers.get("X-Corpus-Token", ""), token):
                self._json({"error": "Refresh the page and try again."}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request size")
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a JSON request")
                values = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(values, dict):
                    raise ValueError("Expected a JSON object")

                def text(key: str) -> str:
                    value = values.get(key, "")
                    if not isinstance(value, str):
                        raise ValueError(f"Field {key} must be a string")
                    return value

                if path == "/api/answer/cancel":
                    try:
                        self._json(jobs.cancel(text("id")), 202)
                    except KeyError:
                        self._json(
                            {
                                "error": "Answer request expired or the service restarted."
                            },
                            404,
                        )
                else:
                    limit = values.get("top_k", 5)
                    if type(limit) is not int or not 1 <= limit <= 20:
                        raise ValueError(
                            "The number of results must be between 1 and 20"
                        )
                    index = store.index(text("id"))
                    question = text("question").strip()
                    if not question:
                        raise ValueError("Enter a question")
                    if path == "/api/answer":
                        job_id = jobs.start(
                            index, question, limit, corpus_id=text("id")
                        )
                        self._json({"id": job_id}, 202)
                        return
                    hits = search(index, question, limit=limit)
                    self._json(
                        {
                            "hits": [
                                {"filename": hit.document_id, "text": hit.text}
                                for hit in hits
                            ]
                        }
                    )
            except AnswerBusyError as error:
                self._json({"error": str(error), "job_id": error.job_id}, 409)
            except (ValueError, UnicodeError) as error:
                self._json({"error": str(error)}, 400)
            except OSError as error:
                self._json(
                    {"error": f"Could not read the index: {error}"},
                    400,
                )
            except Exception as error:
                self.log_error("Request failed: %s", error)
                self._json(
                    {
                        "error": "The action could not be completed. Check the service log."
                    },
                    500,
                )

    class Server(ThreadingHTTPServer):
        def server_close(self) -> None:
            try:
                super().server_close()
            finally:
                if answerer is None and isinstance(model, OCCAnswerer):
                    model.close()

    return Server((host, port), Handler)


def serve_corpus_app(
    *,
    indexes_dir: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    model_path: str = DEFAULT_REPO,
    max_new_tokens: int = 8192,
    model_file: str = DEFAULT_FILE,
    llama_server: str | None = None,
    context_size: int = 16384,
    gpu_layers: str = "auto",
) -> None:
    answerer = OCCAnswerer(
        model_path,
        max_new_tokens,
        model_file=model_file,
        llama_server=llama_server,
        context_size=context_size,
        gpu_layers=gpu_layers,
    )
    try:
        server = create_corpus_server(
            indexes_dir=indexes_dir, host=host, port=port, answerer=answerer
        )
        _serve(server, host)
    finally:
        answerer.close()


def _serve(server: ThreadingHTTPServer, host: str) -> None:
    print(f"Open http://{host}:{server.server_port} in a browser", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server")
    finally:
        server.server_close()
