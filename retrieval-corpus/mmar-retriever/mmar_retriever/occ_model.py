"""OCC-RAG-2B inference through a private, lazily started llama.cpp process."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, perf_counter
from typing import Any, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from mmar_retriever.generation_stream import StreamUpdate, reasoning_text
from mmar_retriever.occ import Answer, check_cancelled, parse_answer

DEFAULT_REPO = "occ-ai/OCC-RAG-2B-GGUF"
DEFAULT_FILE = "OCC-RAG-2B-Q4_K_M.gguf"
LOCAL_SERVER = Path.home() / ".local/share/llama.cpp/b12726/llama-server"


class OCCAnswerer:
    def __init__(
        self,
        model_path: str = DEFAULT_REPO,
        max_new_tokens: int = 8192,
        *,
        model_file: str = DEFAULT_FILE,
        llama_server: str | None = None,
        context_size: int = 16384,
        gpu_layers: str = "auto",
    ) -> None:
        if not 0 < max_new_tokens < context_size:
            raise ValueError("Require 0 < --max-new-tokens < --context-size")
        self.model_path = model_path
        self.model_file = model_file
        self.max_new_tokens = max_new_tokens
        self.context_size = context_size
        self.gpu_layers = gpu_layers
        self.llama_server = llama_server
        self._process: subprocess.Popen[bytes] | None = None
        self._log: BinaryIO | None = None
        self._base = ""
        self._lock = Lock()
        self._closed = Event()
        # Internal requests must not use a machine's HTTP proxy.
        self._http = build_opener(ProxyHandler({}))

    def close(self) -> None:
        self._closed.set()
        self._stop_process()

    def _stop_process(self) -> None:
        with self._lock:
            if self._process is not None:
                if self._process.poll() is None:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait()
                self._process = None
            if self._log is not None:
                self._log.close()
                self._log = None

    def _check(self, cancel: Event | None) -> None:
        check_cancelled(cancel)
        check_cancelled(self._closed)

    def _model_file(self) -> Path:
        path = Path(self.model_path).expanduser()
        if path.exists() or path.suffix.lower() == ".gguf":
            if not path.is_file():
                raise ValueError(f"Model file not found: {path}")
            return path.resolve()
        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import LocalEntryNotFoundError
        except ImportError as error:
            raise RuntimeError(
                "Install project dependencies: uv sync --locked --no-dev"
            ) from error
        try:
            return Path(
                hf_hub_download(self.model_path, self.model_file, local_files_only=True)
            )
        except LocalEntryNotFoundError:
            pass
        try:
            return Path(hf_hub_download(self.model_path, self.model_file))
        except Exception as error:
            raise RuntimeError(
                f"Could not download {self.model_path}/{self.model_file}. "
                "Check the connection and run `hf auth login` with model access."
            ) from error

    def _ensure_server(self, cancel: Event | None) -> None:
        self._check(cancel)
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return
        self._stop_process()
        binary = self.llama_server or shutil.which("llama-server") or str(LOCAL_SERVER)
        if not shutil.which(binary):
            raise RuntimeError(
                "llama-server was not found. Install llama.cpp (tested: b12726) "
                "and pass --llama-server /path/to/llama-server. See README.md."
            )
        model = self._model_file()
        self._check(cancel)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        self._base = f"http://127.0.0.1:{port}"
        with self._lock:
            self._check(cancel)
            self._log = tempfile.TemporaryFile()
            try:
                self._process = subprocess.Popen(
                    [
                        binary,
                        "-m",
                        str(model),
                        "-c",
                        str(self.context_size),
                        "-ngl",
                        self.gpu_layers,
                        "--parallel",
                        "1",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--jinja",
                        "--no-context-shift",
                    ],
                    stdout=self._log,
                    stderr=subprocess.STDOUT,
                )
            except OSError:
                self._log.close()
                self._log = None
                raise
        deadline = monotonic() + 180
        try:
            while monotonic() < deadline:
                self._check(cancel)
                with self._lock:
                    if self._process is None or self._process.poll() is not None:
                        detail = ""
                        if self._log is not None:
                            self._log.seek(0)
                            detail = self._log.read().decode(errors="replace")[-2000:]
                        raise RuntimeError(f"llama-server failed to start. {detail}")
                try:
                    with self._http.open(self._base + "/health", timeout=1) as response:
                        if response.status == 200:
                            return
                except (URLError, TimeoutError):
                    pass
                self._closed.wait(0.1)
            raise RuntimeError("llama-server did not become ready within 180 seconds.")
        except BaseException:
            self._stop_process()
            raise

    def _request(self, route: str, payload: dict[str, Any]) -> Request:
        return Request(
            self._base + route,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )

    def _json(self, route: str, payload: dict[str, Any]) -> Any:
        with self._http.open(self._request(route, payload), timeout=30) as response:
            return json.load(response)

    def answer(
        self,
        question: str,
        documents: list[dict[str, str]],
        *,
        progress: Callable[[str], None] | None = None,
        on_stream: Callable[[StreamUpdate], None] | None = None,
        cancel: Event | None = None,
    ) -> Answer:
        self._check(cancel)
        finished = Event()

        def watch_cancel() -> None:
            while not finished.wait(0.05):
                if self._closed.is_set() or (cancel is not None and cancel.is_set()):
                    # Terminating our private process also interrupts prefill and
                    # unblocks HTTP reads. The next question starts a fresh process.
                    self._stop_process()
                    return

        watcher = Thread(target=watch_cancel, daemon=True)
        watcher.start()
        try:
            if progress and (self._process is None or self._process.poll() is not None):
                progress("loading")
            self._ensure_server(cancel)
            if progress:
                progress("processing_context")
            prompt = self._json(
                "/apply-template",
                {
                    "messages": [{"role": "user", "content": question}],
                    "chat_template_kwargs": {"documents": documents},
                    "add_generation_prompt": True,
                },
            )["prompt"]
            self._check(cancel)
            tokens = self._json("/tokenize", {"content": prompt, "add_special": True})[
                "tokens"
            ]
            if len(tokens) + self.max_new_tokens > self.context_size:
                raise ValueError(
                    "Retrieved context plus --max-new-tokens exceeds --context-size. "
                    "Reduce the number of passages or increase --context-size."
                )
            self._check(cancel)
            started = perf_counter()
            published = started
            completion = ""
            phase = "processing_context"
            generated = 0
            done = False
            update: StreamUpdate
            payload = {
                "prompt": prompt,
                "temperature": 0,
                "n_predict": self.max_new_tokens,
                "stream": True,
                "cache_prompt": False,
                "return_tokens": True,
                "timings_per_token": True,
            }
            with self._http.open(
                self._request("/completion", payload), timeout=300
            ) as response:
                for line in response:
                    self._check(cancel)
                    if not line.startswith(b"data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == b"[DONE]":
                        break
                    item = json.loads(raw)
                    if "error" in item:
                        raise RuntimeError(f"llama.cpp: {item['error']}")
                    completion += item.get("content", "")
                    timings = item.get("timings", {})
                    generated = timings.get(
                        "predicted_n", generated + len(item.get("tokens", []))
                    )
                    if completion:
                        next_phase = (
                            "generating"
                            if "</think>" in completion
                            or completion.lstrip().startswith("{")
                            else "reasoning"
                        )
                        if next_phase != phase:
                            phase = next_phase
                            if progress:
                                progress(phase)
                    now = perf_counter()
                    elapsed = max(now - started, 1e-9)
                    update = {
                        "reasoning": reasoning_text(completion),
                        "metrics": {
                            "answer_tokens": generated,
                            "tokens_per_second": round(generated / elapsed, 2),
                            "generation_seconds": round(elapsed, 3),
                        },
                    }
                    done = bool(item.get("stop"))
                    if on_stream and (done or now - published >= 0.1):
                        on_stream(update)
                        published = now
                    if done:
                        if item.get("truncated"):
                            raise ValueError(
                                "The model context was exceeded. Increase --context-size."
                            )
                        break
            self._check(cancel)
            if not done:
                raise RuntimeError(
                    "llama.cpp disconnected before completing the answer. Try again."
                )
            answer = parse_answer(completion, len(documents))
            answer["reasoning"] = update["reasoning"]
            answer["metrics"] = update["metrics"]
            return answer
        except HTTPError as error:
            self._check(cancel)
            detail = error.read().decode(errors="replace")[:2000]
            raise RuntimeError(
                f"llama.cpp request failed ({error.code}): {detail}"
            ) from error
        except Exception:
            self._check(cancel)
            raise
        finally:
            if self._closed.is_set() or (cancel is not None and cancel.is_set()):
                self._stop_process()
            finished.set()
            watcher.join()
