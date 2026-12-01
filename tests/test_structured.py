import json

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from qiskit.quantum_info import Operator, Statevector

from ketwright.circuit import Circuit, GATES, InputError, MAX_BYTES
from ketwright.verification import _simulate, parse_contract, verify
from ketwright.worker import WorkerError, verify_isolated

BELL = {"qubits": 2, "gates": [{"gate": "h", "qubits": [0]}, {"gate": "cx", "qubits": [0, 1]}]}


def program(gates, qubits=2):
    return Circuit.from_object({"qubits": qubits, "gates": gates})


def check(circuit, *checks):
    return verify(circuit, json.dumps({"qubits": circuit.qubits, "checks": checks}))


@pytest.mark.parametrize("value", [
    '{"qubits":1,"qubits":2,"gates":[]}', '{"qubits":true,"gates":[]}', '{"qubits":0,"gates":[]}',
    '{"qubits":11,"gates":[]}', '{"qubits":2,"gates":[],"file":"untrusted"}',
    '{"qubits":2,"gates":[{"gate":"unsupported","qubits":[0]}]}',
    '{"qubits":2,"gates":[{"gate":"cx","qubits":[0,0]}]}',
    '{"qubits":2,"gates":[{"gate":"cx","qubits":[0,-1]}]}',
    '{"qubits":2,"gates":[{"gate":"cx","qubits":[0,2]}]}',
    '{"qubits":2,"gates":[{"gate":"ry","qubits":[0],"params":[true]}]}',
    '{"qubits":2,"gates":[{"gate":"ry","qubits":[0],"params":[NaN]}]}',
    '{"qubits":2,"gates":[{"gate":"ry","qubits":[0],"params":[1e999]}]}',
    '{"qubits":2,"gates":[{"gate":"ry","qubits":[0],"params":[100]}]}',
    '{"qubits":2,"gates":[{"gate":"ry","qubits":[0]}]}',
    '{"qubits":2,"gates":[{"gate":"h","qubits":[0],"module":"untrusted"}]}',
    '{"qubits":2,"gates":[{"gate":[],"qubits":[0]}]}', 'VERDICT: DONE',
    b'\xff', '[' * 4000, ' ' * (MAX_BYTES + 1), 'π' * (MAX_BYTES // 2 + 1),
])
def test_rejects_malformed_or_unsupported_candidates(value):
    with pytest.raises(InputError):
        Circuit.parse(value)


def test_work_limits():
    for gates in ([{"gate": "x", "qubits": [0]}] * count for count in (129, 257)):
        with pytest.raises(InputError) as exc:
            program(gates)
        assert exc.value.category == "resource"
    circuit = program([{"gate": "x", "qubits": [q]} for _ in range(128) for q in range(2)], 10)
    assert circuit.depth == 128 and len(circuit.gates) == 256
    report = verify_isolated(circuit, '{"qubits":10,"checks":[{"kind":"probabilities","distribution":{"0000000000":1}}]}')
    assert report["status"] == "verified"


def test_worker_enforces_timeout():
    with pytest.raises(WorkerError, match="wall-clock"):
        verify_isolated(program([]), None, timeout=0.001)


def test_canonicalization_ignores_spacing_order_and_empty_parameters():
    a = Circuit.parse('{"qubits":1,"gates":[{"gate":"h","qubits":[0]}]}')
    b = Circuit.parse(' { "gates": [{"params":[],"qubits":[0],"gate":"h"}], "qubits":1 } ')
    assert a.fingerprint() == b.fingerprint()


def test_state_fidelity_distinguishes_relative_phase_and_probabilities_do_not():
    bell = Circuit.from_object(BELL)
    relative = program(BELL["gates"] + [{"gate": "z", "qubits": [0]}])
    global_change = program(BELL["gates"] + [{"gate": "x", "qubits": [0]}, {"gate": "z", "qubits": [0]},
                                            {"gate": "x", "qubits": [0]}, {"gate": "z", "qubits": [0]}])
    state = {"kind": "state", "amplitudes": {"00": [2**-0.5, 0], "11": [2**-0.5, 0]}}
    distribution = {"kind": "probabilities", "distribution": {"00": 0.5, "11": 0.5}}
    assert check(bell, state, distribution).status == "verified"
    assert check(global_change, state).status == "verified"
    assert [x.status for x in check(relative, state, distribution).checks] == ["failed", "verified"]


def test_entanglement_constraints_and_qubit_count():
    bell = Circuit.from_object(BELL)
    entropy = {"kind": "entanglement", "partition": [0], "min_linear_entropy": 0.49}
    assert check(bell, entropy).checks[0].metric == pytest.approx(0.5)
    assert check(program(BELL["gates"][:1]), entropy).status == "failed"
    for constraint in ({"allowed_gates": ["h"]}, {"max_depth": 1}, {"max_gates": 1}):
        assert check(bell, {"kind": "constraints", **constraint}).status == "failed"
    assert verify(bell, '{"qubits":1,"checks":[{"kind":"constraints","max_gates":2}]}').status == "failed"
    assert verify(bell).status == "unverifiable"


@pytest.mark.parametrize("entry", [
    {"kind": "probabilities", "distribution": {"0": 1}},
    {"kind": "probabilities", "distribution": {"00": 0.95}},
    {"kind": "state", "amplitudes": {"00": [0, 0]}},
    {"kind": "state", "amplitudes": {"00": [1, 0]}, "tolerance": 1},
    {"kind": "constraints"}, {"kind": "constraints", "allowed_gates": [["x"]]},
    {"kind": "entanglement", "partition": [0, 0], "min_linear_entropy": 0.49},
    {"kind": "entanglement", "partition": [0], "min_linear_entropy": 0.001, "tolerance": 0.01},
    {"kind": "unitary", "reference": {"qubits": 1, "gates": []}},
])
def test_malformed_contract(entry):
    with pytest.raises(InputError):
        parse_contract(json.dumps({"qubits": 2, "checks": [entry]}))


def test_numeric_and_symbolic_unitary_equivalence():
    reference = {"qubits": 1, "gates": []}
    phase = program([{"gate": g, "qubits": [0]} for g in ("x", "z", "x", "z")], 1)
    wrong = program([{"gate": "z", "qubits": [0]}], 1)
    for kind in ("unitary", "symbolic"):
        criterion = {"kind": kind, "reference": reference}
        assert check(phase, criterion).status == "verified"
        assert check(wrong, criterion).status == "failed"
    rotation = program([{"gate": "rx", "qubits": [0], "params": [0]}], 1)
    assert check(rotation, {"kind": "symbolic", "reference": reference}).status == "unverifiable"
    assert check(program([], 6), {"kind": "unitary", "reference": {"qubits": 6, "gates": []}}).status == "unverifiable"


@pytest.mark.parametrize("name", list(GATES))
def test_every_gate_matches_qiskit(name):
    wires, params = GATES[name]
    circuit = program([{"gate": name, "qubits": list(reversed(range(wires))), "params": [0.83] * params}], 3)
    np.testing.assert_allclose(_simulate(circuit, unitary=True), Operator(circuit.to_qiskit()).data, atol=1e-13)


@st.composite
def gates(draw):
    name = draw(st.sampled_from(sorted(GATES)))
    wires, params = GATES[name]
    indices = draw(st.lists(st.integers(0, 2), min_size=wires, max_size=wires, unique=True))
    angles = draw(st.lists(st.floats(-6, 6, allow_nan=False, allow_infinity=False),
                          min_size=params, max_size=params))
    return {"gate": name, "qubits": indices, "params": angles}


@given(st.lists(gates(), max_size=20))
@settings(max_examples=80, derandomize=True, deadline=None)
def test_composed_circuits_match_qiskit(entries):
    circuit = program(entries, 3)
    qc = circuit.to_qiskit()
    assert Circuit.parse(circuit.to_json()) == circuit
    assert qc.depth() == circuit.depth
    np.testing.assert_allclose(_simulate(circuit)[:, 0], Statevector.from_instruction(qc).data, atol=1e-12)
    np.testing.assert_allclose(_simulate(circuit, unitary=True), Operator(qc).data, atol=1e-12)
