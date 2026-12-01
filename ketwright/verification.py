"""Independent numerical and exact verification of public circuit contracts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from ketwright.circuit import Circuit, GATES, MAX_DEPTH, MAX_GATES, MAX_QUBITS, InputError, decode, integer, number

MAX_UNITARY_QUBITS = 5
MAX_EXACT_QUBITS = 3
MAX_EXACT_GATES = 24
DEFAULT_TOLERANCE = 1e-8
Status = Literal["verified", "failed", "unverifiable"]


@dataclass(frozen=True)
class Check:
    kind: str
    status: Status
    detail: str
    metric: float | None = None


@dataclass(frozen=True)
class Verification:
    status: Status
    checks: tuple[Check, ...]
    qubits: int
    gate_count: int
    depth: int


def _controlled(matrix):
    size = len(matrix) * 2
    result = np.eye(size, dtype=complex)
    result[1::2, 1::2] = matrix
    return result


_X = np.array([[0, 1], [1, 0]])
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1])
_H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
_SWAP = np.eye(4)[[0, 2, 1, 3]]
_CCX = np.eye(8)[[0, 1, 2, 7, 4, 5, 6, 3]]
_STATIC = {
    "id": np.eye(2), "x": _X, "y": _Y, "z": _Z, "h": _H,
    "s": np.diag([1, 1j]), "sdg": np.diag([1, -1j]),
    "t": np.diag([1, (1 + 1j) / math.sqrt(2)]),
    "tdg": np.diag([1, (1 - 1j) / math.sqrt(2)]),
    "cx": _controlled(_X), "cy": _controlled(_Y), "cz": _controlled(_Z),
    "swap": _SWAP, "ccx": _CCX,
}
_ROTATIONS = {"rx": _X, "ry": _Y, "rz": _Z, "rzz": np.diag([1, -1, -1, 1])}


def _matrix(gate):
    if gate.gate in _STATIC:
        return _STATIC[gate.gate]
    (angle,) = gate.params
    if gate.gate in _ROTATIONS:
        axis = _ROTATIONS[gate.gate]
        return math.cos(angle / 2) * np.eye(len(axis)) - 1j * math.sin(angle / 2) * axis
    phase = np.exp(1j * angle)
    return np.diag([1, phase] if gate.gate == "p" else [1, 1, 1, phase])


def _axes(n, wires):
    # q0 is the least-significant basis bit and the first local wire.
    selected = tuple(n - 1 - q for q in reversed(wires))
    return selected + tuple(i for i in range(n) if i not in selected)


def _simulate(circuit, unitary=False):
    n = circuit.qubits
    dimension = 2**n
    state = np.eye(dimension, dtype=complex) if unitary else np.zeros((dimension, 1), dtype=complex)
    if not unitary:
        state[0, 0] = 1
    columns = state.shape[1]
    shape = (2,) * n + (columns,)
    for gate in circuit.gates:
        axes = _axes(n, gate.qubits) + (n,)
        matrix = _matrix(gate)
        moved = state.reshape(shape).transpose(axes)
        state = (matrix @ moved.reshape(len(matrix), -1)).reshape(moved.shape).transpose(np.argsort(axes))
    return state.reshape(dimension, columns)


_FIELDS = {
    "state": {"amplitudes"}, "probabilities": {"distribution"}, "unitary": {"reference"},
    "symbolic": {"reference"}, "entanglement": {"partition", "min_linear_entropy"},
    "constraints": set(),
}
_OPTIONAL = {
    "state": {"tolerance"}, "probabilities": {"tolerance"}, "unitary": {"tolerance"},
    "symbolic": set(), "entanglement": {"tolerance"},
    "constraints": {"allowed_gates", "max_gates", "max_depth"},
}


def _sparse(values, n, amplitudes):
    if type(values) is not dict or not values or len(values) > 2**n:
        raise InputError("expected a sparse map of basis labels")
    result = np.zeros(2**n, dtype=complex if amplitudes else float)
    for label, value in values.items():
        if type(label) is not str or len(label) != n or set(label) - {"0", "1"}:
            raise InputError("invalid basis label")
        if amplitudes:
            if type(value) is not list or len(value) != 2:
                raise InputError("amplitudes are [real, imaginary] pairs")
            result[int(label, 2)] = complex(*(number(x, -1, 1, "amplitude component") for x in value))
        else:
            result[int(label, 2)] = number(value, 0, 1, "probability")
    norm = float(np.linalg.norm(result)**2 if amplitudes else result.sum())
    if abs(norm - 1) > 1e-10:
        raise InputError("reference is not normalized")
    return result / (math.sqrt(norm) if amplitudes else norm)


def parse_contract(raw: str | bytes):
    obj = decode(raw)
    if type(obj) is not dict or set(obj) != {"qubits", "checks"}:
        raise InputError("contract requires exactly qubits and checks")
    n = integer(obj["qubits"], 1, MAX_QUBITS, "contract qubits")
    entries = obj["checks"]
    if type(entries) is not list or not 1 <= len(entries) <= 8:
        raise InputError("contract requires between 1 and 8 checks")
    checks = []
    for entry in entries:
        kind = entry.get("kind") if type(entry) is dict else None
        if type(kind) is not str or kind not in _FIELDS:
            raise InputError("unsupported contract check")
        fields = _FIELDS[kind] | {"kind"}
        if not fields <= set(entry) <= fields | _OPTIONAL[kind]:
            raise InputError(f"invalid fields in {kind} check")
        tol = number(entry.get("tolerance", DEFAULT_TOLERANCE), 1e-12, 1e-2, "tolerance")
        if kind == "state":
            target = _sparse(entry["amplitudes"], n, True)
        elif kind == "probabilities":
            target = _sparse(entry["distribution"], n, False)
        elif kind in {"unitary", "symbolic"}:
            target = Circuit.from_object(entry["reference"])
            if target.qubits != n:
                raise InputError("reference qubit count differs from contract")
        elif kind == "entanglement":
            partition = entry["partition"]
            if type(partition) is not list or not 1 <= len(partition) < n:
                raise InputError("entanglement requires a nonempty proper partition")
            wires = tuple(integer(q, 0, n - 1, "partition qubit") for q in partition)
            if len(set(wires)) != len(wires):
                raise InputError("partition qubits must be distinct")
            threshold = number(entry["min_linear_entropy"], 1e-6, 1, "min_linear_entropy")
            if threshold <= tol:
                raise InputError("entanglement threshold must exceed tolerance")
            target = (wires, threshold)
        else:
            allowed = entry.get("allowed_gates", list(GATES))
            if (type(allowed) is not list or len(allowed) > len(GATES)
                    or any(type(g) is not str or g not in GATES for g in allowed)
                    or len(set(allowed)) != len(allowed)):
                raise InputError("invalid allowed_gates")
            if set(entry) == {"kind"}:
                raise InputError("constraints check requires at least one limit")
            target = (set(allowed), integer(entry.get("max_gates", MAX_GATES), 0, MAX_GATES, "max_gates"),
                      integer(entry.get("max_depth", MAX_DEPTH), 0, MAX_DEPTH, "max_depth"))
        checks.append((kind, tol, target))
    return n, checks


def _verdict(kind, passed, detail, metric=None):
    return Check(kind, "verified" if passed else "failed", detail, metric)


def _equivalence(a, b):
    overlap = np.vdot(b, a)
    phase = overlap / abs(overlap) if abs(overlap) else 1
    return float(np.max(np.abs(a - phase * b)))


def _symbolic(a, b):
    kind = "symbolic"
    if a.qubits > MAX_EXACT_QUBITS or max(len(a.gates), len(b.gates)) > MAX_EXACT_GATES:
        return Check(kind, "unverifiable", "exact work budget exceeded")
    if any(g.params for circuit in (a, b) for g in circuit.gates):
        return Check(kind, "unverifiable", "exact mode supports parameter-free gates")
    try:
        import sympy as s
    except ImportError:
        return Check(kind, "unverifiable", "SymPy is unavailable")

    def exact(circuit):
        root = s.sqrt(2) / 2
        special = {
            "h": s.Matrix([[root, root], [root, -root]]),
            "t": s.diag(1, root * (1 + s.I)), "tdg": s.diag(1, root * (1 - s.I)),
        }
        result = s.eye(2**circuit.qubits)
        for gate in circuit.gates:
            local = special.get(gate.gate)
            if local is None:
                local = s.Matrix([[int(complex(v).real) + int(complex(v).imag) * s.I
                                   for v in row] for row in _STATIC[gate.gate]])
            full = s.zeros(result.rows)
            masks = [1 << q for q in gate.qubits]
            for column in range(result.cols):
                local_column = sum(1 << i for i, mask in enumerate(masks) if column & mask)
                base = column & ~sum(masks)
                for local_row in range(local.rows):
                    row = base | sum(mask for i, mask in enumerate(masks) if local_row & (1 << i))
                    full[row, column] = local[local_row, local_column]
            result = (full * result).applyfunc(s.expand)
        return result

    left, right = exact(a), exact(b)
    pivot = next(i for i, element in enumerate(right) if element != 0)
    normal = left[pivot] * s.conjugate(left[pivot]) - right[pivot] * s.conjugate(right[pivot])
    equal = s.expand(normal) == 0 and all(
        s.expand(x * right[pivot] - y * left[pivot]) == 0 for x, y in zip(left, right)
    )
    return _verdict(kind, equal, "exact unitary equivalence up to global phase")


def verify(circuit: Circuit, raw_contract: str | bytes | None = None) -> Verification:
    """Evaluate trusted public criteria. The caller controls the contract."""
    circuit = Circuit.parse(circuit.to_json())
    if raw_contract is None:
        _simulate(circuit)
        outcomes = [Check("contract", "unverifiable", "no public verification contract")]
    else:
        n, checks = parse_contract(raw_contract)
        if circuit.qubits != n:
            outcomes = [Check("qubits", "failed", f"expected {n} qubits")]
        else:
            outcomes = _evaluate(circuit, checks)
    statuses = {check.status for check in outcomes}
    status = "failed" if "failed" in statuses else "unverifiable" if "unverifiable" in statuses else "verified"
    return Verification(status, tuple(outcomes), circuit.qubits, len(circuit.gates), circuit.depth)


def _evaluate(circuit, checks):
    n = circuit.qubits
    state, operator = None, None
    outcomes = []
    for kind, tol, target in checks:
        if kind in {"state", "probabilities", "entanglement"} and state is None:
            state = _simulate(circuit)[:, 0]
        if kind == "state":
            fidelity = min(1.0, float(abs(np.vdot(target, state))**2))
            outcome = _verdict(kind, 1 - fidelity <= tol, "state fidelity", fidelity)
        elif kind == "probabilities":
            tv = float(np.abs(np.abs(state)**2 - target).sum() / 2)
            outcome = _verdict(kind, tv <= tol, "total variation distance", tv)
        elif kind == "entanglement":
            wires, threshold = target
            matrix = state.reshape((2,) * n).transpose(_axes(n, wires)).reshape(2**len(wires), -1)
            weights = np.linalg.svd(matrix, compute_uv=False)**2
            entropy = max(0.0, 1 - float(weights @ weights))
            outcome = _verdict(kind, entropy + tol >= threshold, "bipartite linear entropy", entropy)
        elif kind == "unitary":
            if n > MAX_UNITARY_QUBITS:
                outcomes.append(Check(kind, "unverifiable", "unitary work budget exceeded"))
                continue
            if operator is None:
                operator = _simulate(circuit, unitary=True)
            error = _equivalence(operator, _simulate(target, unitary=True))
            outcome = _verdict(kind, error <= tol, "phase-aligned maximum entry error", error)
        elif kind == "symbolic":
            outcome = _symbolic(circuit, target)
        else:
            allowed, max_gates, max_depth = target
            banned = sorted({gate.gate for gate in circuit.gates} - allowed)
            within = len(circuit.gates) <= max_gates and circuit.depth <= max_depth
            detail = f"disallowed gates={banned}, max_gates={max_gates}, max_depth={max_depth}"
            outcome = _verdict(kind, not banned and within, detail)
        outcomes.append(outcome)
    return outcomes
