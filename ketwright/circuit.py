"""Strict, non-executable circuit format and conversion to Qiskit."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

MAX_BYTES = 32_768
MAX_QUBITS = 10
MAX_GATES = 256
MAX_DEPTH = 128
MAX_ANGLE = 8 * math.tau
# Number of qubits and number of real parameters for each built-in operation.
GATES = {
    "id": (1, 0), "x": (1, 0), "y": (1, 0), "z": (1, 0),
    "h": (1, 0), "s": (1, 0), "sdg": (1, 0), "t": (1, 0), "tdg": (1, 0),
    "rx": (1, 1), "ry": (1, 1), "rz": (1, 1), "p": (1, 1),
    "cx": (2, 0), "cy": (2, 0), "cz": (2, 0), "cp": (2, 1),
    "swap": (2, 0), "rzz": (2, 1), "ccx": (3, 0),
}


class InputError(ValueError):
    def __init__(self, message: str, category: str = "validation"):
        super().__init__(message)
        self.category = category


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError("duplicate JSON key", "syntax")
        result[key] = value
    return result


def _invalid_constant(_):
    raise InputError("non-finite JSON number", "syntax")


def decode(raw: str | bytes):
    if type(raw) not in (str, bytes):
        raise InputError("expected JSON text", "syntax")
    if len(raw) > MAX_BYTES:
        raise InputError("JSON exceeds the byte limit", "resource")
    try:
        data = raw.encode("utf-8") if isinstance(raw, str) else raw
        if len(data) > MAX_BYTES:
            raise InputError("JSON exceeds the byte limit", "resource")
        return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_pairs,
                          parse_constant=_invalid_constant)
    except InputError:
        raise
    except (ValueError, RecursionError):
        raise InputError("invalid UTF-8 JSON", "syntax") from None


def read_json_text(path: Path) -> bytes:
    with path.open("rb") as stream:
        return stream.read(MAX_BYTES + 1)


def integer(value, low: int, high: int, name: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise InputError(f"{name} must be an integer in [{low}, {high}]")
    return value


def number(value, low: float, high: float, name: str) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise InputError(f"{name} must be a finite number in [{low}, {high}]")
    return float(value) or 0.0


@dataclass(frozen=True)
class Gate:
    gate: str
    qubits: tuple[int, ...]
    params: tuple[float, ...]


@dataclass(frozen=True)
class Circuit:
    qubits: int
    gates: tuple[Gate, ...]
    depth: int

    @classmethod
    def parse(cls, raw: str | bytes) -> Circuit:
        return cls.from_object(decode(raw))

    @classmethod
    def from_object(cls, obj) -> Circuit:
        if type(obj) is not dict or set(obj) != {"qubits", "gates"}:
            raise InputError("circuit requires exactly qubits and gates")
        n = integer(obj["qubits"], 1, MAX_QUBITS, "qubits")
        if type(obj["gates"]) is not list:
            raise InputError("gates must be an array")
        if len(obj["gates"]) > MAX_GATES:
            raise InputError("gate count exceeds the limit", "resource")
        gates = []
        used_at = [0] * n
        for i, entry in enumerate(obj["gates"]):
            gates.append(_gate(entry, n, i))
            wires = gates[-1].qubits
            layer = max(used_at[q] for q in wires) + 1
            if layer > MAX_DEPTH:
                raise InputError("circuit depth exceeds the limit", "resource")
            for q in wires:
                used_at[q] = layer
        return cls(n, tuple(gates), max(used_at))

    def to_json(self) -> str:
        return json.dumps({"qubits": self.qubits, "gates": [asdict(g) for g in self.gates]},
                          separators=(",", ":"), allow_nan=False)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    def to_qiskit(self):
        from qiskit import QuantumCircuit

        # Validate again when this public dataclass was constructed directly.
        circuit = Circuit.parse(self.to_json())
        qc = QuantumCircuit(circuit.qubits)
        for gate in circuit.gates:
            getattr(qc, gate.gate)(*gate.params, *gate.qubits)
        return qc


def _gate(entry, n: int, i: int) -> Gate:
    if type(entry) is not dict or not {"gate", "qubits"} <= set(entry) <= {"gate", "qubits", "params"}:
        raise InputError(f"gate {i}: expected gate, qubits, and optional params")
    name = entry["gate"]
    if type(name) is not str or name not in GATES:
        raise InputError(f"gate {i}: unsupported gate")
    arity, nparams = GATES[name]
    wires, params = entry["qubits"], entry.get("params", [])
    if type(wires) is not list or len(wires) != arity:
        raise InputError(f"gate {i}: expected {arity} qubit indices")
    qubits = tuple(integer(q, 0, n - 1, f"gate {i} qubit") for q in wires)
    if len(set(qubits)) != arity:
        raise InputError(f"gate {i}: qubit indices must be distinct")
    if type(params) is not list or len(params) != nparams:
        raise InputError(f"gate {i}: expected {nparams} parameters")
    return Gate(name, qubits, tuple(number(p, -MAX_ANGLE, MAX_ANGLE, f"gate {i} angle") for p in params))
