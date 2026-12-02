"""Shared helpers for the baseline test suite.

The package is not installed in the environment used by ``scripts/run_tests.py``,
so ``src`` is put on ``sys.path`` here. Every test module imports this first.
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vdbsmith.executor import ExecutionResult  # noqa: E402
from vdbsmith.state import StateProfile  # noqa: E402

DEFAULT_VECTOR_FIELD = "embedding"
DEFAULT_DIMENSION = 4
DEFAULT_SCALAR_FIELDS = {"year": "int", "category": "string", "active": "bool"}


def make_state(**overrides) -> StateProfile:
    """Build a small deterministic StateProfile for tests."""
    params = {
        "collection": "demo",
        "vector_fields": {DEFAULT_VECTOR_FIELD: DEFAULT_DIMENSION},
        "metric": "COSINE",
        "scalar_fields": dict(DEFAULT_SCALAR_FIELDS),
        "row_count": 50,
    }
    params.update(overrides)
    return StateProfile(**params)


class StubExecutor:
    """Deterministic stand-in for HttpExecutor: records requests, never touches the network.

    ``vdb_code``/``vdb_message`` mirror the body-level status Milvus reports while the HTTP
    status stays 200, which is what the engine's failure signal keys on.
    """

    def __init__(
        self,
        status: int = 200,
        error: str | None = None,
        response_bytes: int = 128,
        vdb_code: int | None = None,
        vdb_message: str | None = None,
    ):
        self.status = status
        self.error = error
        self.response_bytes = response_bytes
        self.vdb_code = vdb_code
        self.vdb_message = vdb_message
        self.requests = []

    def execute(self, request):
        self.requests.append(request)
        return ExecutionResult(
            status=self.status,
            elapsed_ms=1.5,
            response_bytes=self.response_bytes,
            error=self.error,
            body=json.dumps({"code": self.vdb_code, "message": self.vdb_message}) if self.vdb_code is not None else "",
            vdb_code=self.vdb_code,
            vdb_message=self.vdb_message,
        )


def write_bytes(path: Path, data: bytes) -> Path:
    """Write raw bytes, bypassing the text-encoding layer the tests are probing."""
    path.write_bytes(data)
    return path


def run_cli(argv: list[str]) -> tuple[int | None, str, str]:
    """Invoke ``vdbsmith.cli.main`` in-process and capture (exit_code, stdout, stderr)."""
    from vdbsmith.cli import main

    out, err = io.StringIO(), io.StringIO()
    exit_code: int | None = None
    with redirect_stdout(out), redirect_stderr(err), patch.object(sys, "argv", ["vdbsmith", *argv]):
        try:
            main()
        except SystemExit as exc:  # argparse reports usage errors this way
            exit_code = exc.code if isinstance(exc.code, int) else 1
    return exit_code, out.getvalue(), err.getvalue()


def run_cli_json(argv: list[str]) -> tuple[int | None, object, str]:
    """Same as :func:`run_cli` but parse stdout as JSON ``None`` when stdout is empty."""
    exit_code, out, err = run_cli(argv)
    payload = json.loads(out) if out.strip() else None
    return exit_code, payload, err
