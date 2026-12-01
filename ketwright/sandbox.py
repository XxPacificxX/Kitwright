"""Run model-written code in a separate Python process and recover its circuit.

This is process isolation, not a security sandbox: the code runs with your
user's permissions. It gets a fresh temp directory, a timeout, and an
environment with API keys and tokens removed.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qiskit import QuantumCircuit, qpy

RUNNER = Path(__file__).with_name("_runner.py")
DEFAULT_TIMEOUT = 120.0
_RUNTIME_ENV = {"SYSTEMROOT", "WINDIR", "PATH", "TMP", "TEMP", "TMPDIR",
                "LANG", "LC_ALL", "LC_CTYPE", "LD_LIBRARY_PATH"}
_MAX_QPY = 8 * 1024**2
_MAX_RESULT = 64 * 1024


@dataclass
class RunResult:
    ok: bool
    error: str | None
    stdout: str
    circuit: QuantumCircuit | None
    seconds: float
    expected: Any = None  # the script's own `expected` prediction, if it defined one
    expected_error: str | None = None


def _child_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in _RUNTIME_ENV}
    env["MPLBACKEND"] = "Agg"  # never open plot windows
    return env


def run_code(code: str, timeout: float = DEFAULT_TIMEOUT) -> RunResult:
    """Execute trusted code in a child interpreter and return its circuit."""
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ketwright-", ignore_cleanup_errors=True) as tmp:
        workdir = Path(tmp)
        (workdir / "candidate.py").write_text(code, encoding="utf-8")
        cmd = [sys.executable, "-I", "-X", "utf8", str(RUNNER), str(workdir)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=workdir,
                env=_child_env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return RunResult(False, f"The script did not finish within {timeout:.0f} seconds.", "", None,
                             time.perf_counter() - start)

        result_file = workdir / "result.json"
        if not result_file.exists():
            return RunResult(False, f"The Python process returned no result (exit code {proc.returncode}).", "",
                             None, time.perf_counter() - start)

        circuit = None
        try:
            with result_file.open("rb") as stream:
                data = stream.read(_MAX_RESULT + 1)
            if len(data) > _MAX_RESULT:
                raise ValueError("large result")
            result = json.loads(data)
            if not isinstance(result, dict):
                raise ValueError("invalid result")
            if result.get("ok"):
                with (workdir / "circuit.qpy").open("rb") as stream:
                    qpy_bytes = stream.read(_MAX_QPY + 1)
                if len(qpy_bytes) > _MAX_QPY:
                    raise ValueError("large circuit")
                (circuit,) = qpy.load(io.BytesIO(qpy_bytes))
        except Exception:
            return RunResult(False, "The legacy runner returned an unreadable or over-budget artifact.", "",
                             None, time.perf_counter() - start)
        return RunResult(
            ok=bool(result.get("ok")),
            error=result.get("error"),
            stdout=result.get("stdout", ""),
            circuit=circuit,
            seconds=time.perf_counter() - start,
            expected=result.get("expected"),
            expected_error=result.get("expected_error"),
        )
