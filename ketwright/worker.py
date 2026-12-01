"""Wall-clock bounded execution of the fixed, data-only verifier."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    # Isolated mode omits the script directory. Restore this package root only.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ketwright.circuit import Circuit, MAX_BYTES

WORKER_TIMEOUT = 10
MAX_RESULT_BYTES = 16_384


class WorkerError(RuntimeError):
    """A verification worker failed or timed out."""


def verify_isolated(circuit: Circuit, contract: str | None, *, timeout: float = WORKER_TIMEOUT) -> dict[str, Any]:
    # Only a narrow platform/runtime environment reaches the fixed worker.
    keys = {"SYSTEMROOT", "WINDIR", "PATH", "TMP", "TEMP", "TMPDIR", "LD_LIBRARY_PATH"}
    env = {key: value for key, value in os.environ.items() if key.upper() in keys}
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    cmd = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), "--worker"]
    raw_circuit = circuit.to_json()
    if len(raw_circuit) > MAX_BYTES or (contract is not None and len(contract) > MAX_BYTES):
        raise WorkerError("verification inputs exceeded the transport limit")
    payload = json.dumps([raw_circuit, contract]).encode()
    try:
        completed = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, env=env, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise WorkerError("verification exceeded the wall-clock limit") from None
    except OSError:
        raise WorkerError("verification worker could not start") from None
    if completed.returncode or len(completed.stdout) > MAX_RESULT_BYTES:
        raise WorkerError("verification worker failed or exceeded its resource limits")
    try:
        result = json.loads(completed.stdout)
        if not isinstance(result, dict):
            raise ValueError
        return result
    except ValueError:
        raise WorkerError("verification worker returned an invalid result") from None


def _limit_resources():
    if sys.platform != "linux":
        return
    import resource

    for kind, maximum in ((resource.RLIMIT_CPU, 6), (resource.RLIMIT_AS, 768 * 1024**2)):
        _, inherited_hard = resource.getrlimit(kind)
        if inherited_hard != resource.RLIM_INFINITY:
            maximum = min(maximum, inherited_hard)
        resource.setrlimit(kind, (maximum, maximum))


def _main():
    from dataclasses import asdict

    _limit_resources()
    from ketwright.verification import verify

    try:
        # Two bounded inputs plus JSON escaping overhead.
        raw_circuit, contract = json.loads(sys.stdin.buffer.read(256 * 1024 + 1))
        result = asdict(verify(Circuit.parse(raw_circuit), contract))
    except (ValueError, MemoryError):
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    raise SystemExit(_main())
