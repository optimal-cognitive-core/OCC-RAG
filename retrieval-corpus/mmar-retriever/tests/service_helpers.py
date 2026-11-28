"""HTTP helpers for the OCC document service tests."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.request import Request, urlopen

from mmar_retriever.corpus_service import create_corpus_server
from mmar_retriever.occ import Answerer


@contextmanager
def running(
    storage: Path, answerer: Answerer | None = None
) -> Iterator[tuple[str, str]]:
    server = create_corpus_server(indexes_dir=storage, port=0, answerer=answerer)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(url, timeout=5) as response:
            page = response.read().decode()
        assert 'id="corpus"' in page and 'id="create-form"' not in page
        match = re.search(r"const token = '([^']+)'", page)
        assert match
        yield url, match.group(1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request(url: str, token: str, path: str, data: object = None) -> Any:
    body = None if data is None else json.dumps(data).encode()
    req = Request(
        url + path,
        data=body,
        headers={"Content-Type": "application/json", "X-Corpus-Token": token},
    )
    with urlopen(req, timeout=5) as response:
        return json.loads(response.read())
