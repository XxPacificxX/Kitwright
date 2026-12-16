"""Write public verification contracts for the benchmark's state-preparation tasks.

    python tools/make_public_contracts.py results/contracts/

A public contract is what an operator would hand the agent as a specification:
here, the target state of each `statevector` task, taken from its reference
circuit. Structured generation in `mathematical` (and `adaptive`) strategy uses
it to give the model numerical feedback; the hidden grader in ketwright/checks.py
still decides pass or fail. Because the contract states the exact target, this
is an oracle-specification condition and should be reported as such.

Unitary, reduced-state and distribution tasks get no contract (their structured
equivalents need measurement or library gates the schema does not cover) and
are listed as skipped; the agent reports them as `unverifiable`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ketwright import sim
from ketwright.tasks import TASKS
from ketwright.verification import parse_contract

CUTOFF = 1e-12


def state_contract(task) -> dict:
    ref = task.reference()
    n = ref.num_qubits
    vec = sim.final_statevector(ref).data
    amps = {format(i, f"0{n}b"): [float(a.real), float(a.imag)] for i, a in enumerate(vec) if abs(a) > CUTOFF}
    return {"qubits": n, "checks": [{"kind": "state", "amplitudes": amps}]}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for task in TASKS:
        if task.kind != "statevector" or task.reference().num_qubits > 10:
            skipped.append(f"{task.id} ({task.kind})")
            continue
        contract = state_contract(task)
        text = json.dumps(contract, indent=1)
        parse_contract(text)  # fails loudly if the verifier would reject it
        (out / f"{task.id}.json").write_text(text + "\n", encoding="utf-8")
        written.append(task.id)
    print(f"wrote {len(written)} contracts to {out}")
    print(f"skipped {len(skipped)}: " + ", ".join(skipped))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
