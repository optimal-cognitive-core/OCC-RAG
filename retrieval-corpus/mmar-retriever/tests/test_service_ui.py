"""Exercise page reloads and network recovery using the actual UI script."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_answer_recovery_ui() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the UI script regression check")
    tests = Path(__file__).parent
    subprocess.run(
        [
            node,
            str(tests / "service_ui.cjs"),
            str(tests.parent / "mmar_retriever" / "corpora.html"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
