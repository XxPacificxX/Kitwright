"""Offline legacy replay entry point for the constrained container in SECURITY.md."""

import json
import sys

from ketwright.circuit import MAX_BYTES
from ketwright.sandbox import run_code


def main() -> int:
    data = sys.stdin.buffer.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        print(json.dumps({"ok": False, "error": "legacy source exceeds the byte limit"}))
        return 2
    try:
        source = data.decode("utf-8")
    except UnicodeError:
        print(json.dumps({"ok": False, "error": "legacy source must be UTF-8"}))
        return 2
    result = run_code(source, timeout=10)
    report = {"ok": False, "error": result.error} if result.circuit is None else {
        "ok": result.ok, "seconds": result.seconds, "qubits": result.circuit.num_qubits,
        "gates": result.circuit.size(), "depth": result.circuit.depth(),
    }
    print(json.dumps(report, ensure_ascii=True))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
