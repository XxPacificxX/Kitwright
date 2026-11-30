"""Predict-then-compare: check the circuit against the model's own prediction.

In "predict" mode, once a script runs, the model is asked (before it sees any
output) to write `expected`: the measurement probabilities a correct solution
must produce, worked out from the task. The harness compares that with the
simulator. A match ends the loop; a mismatch goes back to the model as a concrete
discrepancy. The comparison is mechanical, so the model no longer grades its own
answer by reading numbers.

This uses only the model's own prediction, never the hidden evaluation checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp

from ketwright import sim

TOLERANCE = 0.10  # largest total variation distance that still counts as a match
MAX_INPUTS = 8
SHOTS = 2000
SEED = 11  # differs from the observation and checker seeds
_BITS = re.compile(r"[01]+")


@dataclass
class InputComparison:
    input: str
    expected: dict[str, float]
    actual: dict[str, float]
    distance: float
    matched: bool
    note: str = ""


@dataclass
class PredictionCheck:
    matched: bool
    error: str | None = None
    rows: list[InputComparison] = field(default_factory=list)

    def report(self) -> str:
        if self.error:
            return f"Prediction check: {self.error}"
        lines = ["Prediction check (your `expected` vs. what the simulator gives):"]
        for r in self.rows:
            verdict = "MATCH" if r.matched else "MISMATCH"
            lines.append(f"  input |{r.input}>: {verdict} (total variation distance {r.distance:.3f})")
            if not r.matched:
                lines.append(f"    you predicted:     {_fmt(r.expected)}")
                lines.append(f"    the circuit gives: {_fmt(r.actual)}")
            if r.note:
                lines.append(f"    note: {r.note}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "error": self.error,
            "rows": [{"input": r.input, "distance": round(r.distance, 4), "matched": r.matched} for r in self.rows],
        }


def _fmt(dist: dict[str, float], top: int = 8) -> str:
    items = sorted(dist.items(), key=lambda kv: -kv[1])[:top]
    more = len(dist) - len(items)
    body = ", ".join(f"'{k}': {v:.3f}" for k, v in items)
    return "{" + body + (f", ... {more} more" if more > 0 else "") + "}"


def normalize_expected(raw: Any, n_qubits: int) -> dict[str, dict[str, float]]:
    """Turn `expected` into {input bitstring: {outcome bitstring: probability}}.

    A flat {outcome: probability} dict is shorthand for the all-zeros input.
    Raises ValueError with a message meant for the model.
    """
    if not isinstance(raw, dict) or not raw:
        raise ValueError("`expected` must be a non-empty dict")
    if all(isinstance(v, (int, float)) for v in raw.values()):
        raw = {"0" * n_qubits: raw}
    out: dict[str, dict[str, float]] = {}
    for inp, dist in raw.items():
        key = str(inp).replace(" ", "")
        if not _BITS.fullmatch(key) or len(key) != n_qubits:
            raise ValueError(f"input '{inp}' must be a bitstring of {n_qubits} bits written q{n_qubits - 1}...q0")
        if not isinstance(dist, dict) or not dist:
            raise ValueError(f"the value for input '{inp}' must be a non-empty dict of outcome probabilities")
        clean: dict[str, float] = {}
        for outcome, p in dist.items():
            o = str(outcome).replace(" ", "")
            if not _BITS.fullmatch(o):
                raise ValueError(f"outcome '{outcome}' is not a bitstring of 0s and 1s")
            if not isinstance(p, (int, float)) or p < 0:
                raise ValueError(f"the probability for outcome '{outcome}' must be a number >= 0")
            clean[o] = clean.get(o, 0.0) + float(p)
        out[key] = clean
    if len(out) > MAX_INPUTS:
        raise ValueError(f"give at most {MAX_INPUTS} inputs")
    return out


def actual_distribution(qc: QuantumCircuit, input_bits: str) -> dict[str, float]:
    """Outcome probabilities when the circuit starts from basis state `input_bits` (q{n-1}...q0)."""
    full = qc.copy_empty_like()
    for q, bit in enumerate(reversed(input_bits)):
        if bit == "1":
            full.x(q)
    full.compose(qc, inplace=True)
    if _measures(full):
        return sim.probabilities(sim.sample_counts(full, shots=SHOTS, seed=SEED))
    probs = sim.final_statevector(full).probabilities_dict()
    return {k: float(v) for k, v in probs.items() if v > 1e-9}


MAX_INVALID_PREDICTIONS = 2  # invalid replies to one prediction request before the loop gives up


def _measures(qc: QuantumCircuit) -> bool:
    return sim.has_measurements(qc) or any(isinstance(i.operation, ControlFlowOp) for i in qc.data)


def _unitary_up_to_final_measurements(qc: QuantumCircuit) -> bool:
    try:
        sim.coherent_part(qc, allow_initialize=True)
    except sim.NotUnitaryError:
        return False
    return True


def check_prediction(qc: QuantumCircuit, raw_expected: Any, expected_error: str | None = None,
                     rescale: bool = False) -> PredictionCheck:
    """Compare the circuit with a prediction.

    `rescale=True` scales each input's probabilities to add up to 1 instead of
    rejecting them (used after the model has already been asked once to fix them).
    """
    if expected_error:
        return PredictionCheck(False, expected_error)
    if raw_expected is None:
        return PredictionCheck(False, "the script did not define `expected`")
    try:
        expected = normalize_expected(raw_expected, qc.num_qubits)
    except ValueError as exc:
        return PredictionCheck(False, str(exc))
    zeros = "0" * qc.num_qubits
    if list(expected) == [zeros] and _unitary_up_to_final_measurements(qc):
        dist = expected[zeros]
        top = max(dist, key=dist.get)
        if set(top) <= {"0"} and dist[top] >= 0.95 * sum(dist.values()):
            return PredictionCheck(False, f"predicting that |{zeros}> gives all zeros is also true of an empty "
                                          "circuit, so it cannot check anything. Map at least 2 more input basis "
                                          "states to what the circuit should do to them.")
    rows = []
    for inp, exp in expected.items():
        try:
            act = actual_distribution(qc, inp)
        except Exception as exc:  # noqa: BLE001
            return PredictionCheck(False, f"could not simulate input |{inp}>: {type(exc).__name__}: {exc}")
        total = sum(exp.values())
        note = ""
        if abs(total - 1.0) > 0.05:
            if not rescale or total <= 0:
                return PredictionCheck(False, f"the probabilities for input |{inp}> add up to {total:.3f}, not 1.")
            exp = {k: v / total for k, v in exp.items()}
            note = f"your probabilities added up to {total:.3f}, so they were rescaled to add up to 1"
        widths = {len(k) for k in act}
        if any(len(k) not in widths for k in exp):
            note = (note + "; " if note else "") + (
                f"the circuit's outcomes have {sorted(widths)} bits, but some predicted outcomes do not")
        distance = sim.total_variation(act, exp)
        rows.append(InputComparison(inp, exp, act, distance, distance <= TOLERANCE, note))
    return PredictionCheck(all(r.matched for r in rows), None, rows)
