"""Child-process entry point: run one generated script and save its `qc`.

Usage: python -I -X utf8 _runner.py <workdir>

Reads <workdir>/candidate.py, executes it, and writes <workdir>/result.json
(plus <workdir>/circuit.qpy when a QuantumCircuit named `qc` was produced).
This file is run as a standalone script, so it imports nothing from ketwright.
"""

import contextlib
import io
import json
import sys
import traceback
from pathlib import Path

MAX_OUTPUT = 4000


class RecentOutput(io.TextIOBase):
    def __init__(self):
        self.text = ""

    def write(self, value):
        self.text = (self.text + value[-MAX_OUTPUT:])[-MAX_OUTPUT:]
        return len(value)


def _short_traceback() -> str:
    text = traceback.format_exc()
    # Drop the runner's own frames so the model sees only its code.
    marker = 'File "candidate.py"'
    first = text.find(marker)
    if first != -1:
        text = "Traceback (most recent call last):\n  " + text[first:]
    # Library paths sit under the user's home folder; keep usernames out of reports and logs.
    for prefix in {sys.prefix, sys.base_prefix}:
        text = text.replace(prefix, "<python>")
    try:
        text = text.replace(str(Path.home()), "~")
    except RuntimeError:
        # The reduced legacy environment deliberately omits home-directory variables.
        pass
    return text[-3000:]


def _plain(value, depth=0):
    """Convert the script's `expected` into JSON-safe dicts/str/float, or raise ValueError."""
    if depth > 3:
        raise ValueError("it is nested too deeply")
    if isinstance(value, dict):
        return {str(k): _plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, bool) or isinstance(value, complex):
        raise ValueError(f"{value!r} is not a probability")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{value!r} is not a probability or a dict") from None


def main() -> int:
    workdir = Path(sys.argv[1])
    source = (workdir / "candidate.py").read_text(encoding="utf-8")
    result = {"ok": False, "error": None, "stdout": ""}
    namespace = {"__name__": "__main__", "__file__": "candidate.py"}
    buffer = RecentOutput()
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            exec(compile(source, "candidate.py", "exec"), namespace)
    except BaseException:  # noqa: BLE001 - report SystemExit/KeyboardInterrupt too
        result["error"] = _short_traceback()
    else:
        from qiskit import QuantumCircuit, qpy

        qc = namespace.get("qc")
        if qc is None:
            result["error"] = "The script ran, but it did not define a top-level variable named `qc`."
        elif not isinstance(qc, QuantumCircuit):
            result["error"] = f"`qc` must be a qiskit.QuantumCircuit, but it is a {type(qc).__name__}."
        else:
            try:
                with open(workdir / "circuit.qpy", "wb") as fh:
                    qpy.dump(qc, fh)
                result["ok"] = True
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"The circuit could not be serialized with QPY: {type(exc).__name__}: {exc}"
        if "expected" in namespace:
            try:
                result["expected"] = _plain(namespace["expected"])
            except ValueError as exc:
                result["expected_error"] = f"`expected` could not be read: {exc}"
    result["stdout"] = buffer.text
    (workdir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
