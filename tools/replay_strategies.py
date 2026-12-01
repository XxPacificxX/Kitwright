"""Reproduce an offline strategy-control experiment with scripted replies."""

import argparse
import json
from pathlib import Path

from qiskit import QuantumCircuit

from ketwright.backends import Reply, Usage
from ketwright.experiment import evaluate_benchmark
from ketwright.tasks import Task


class ReplayBackend:
    name = "scripted"
    model = "fixture-v1"

    def __init__(self, replies):
        self.replies = iter(replies)

    def new_conversation(self, system):
        return self

    def send(self, prompt):
        return Reply(json.dumps(next(self.replies), separators=(",", ":")), Usage(calls=1))


def bell_reference():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    return circuit


def replay(config_path: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    tasks = [Task(name, "scripted", "Prepare the two-qubit Bell state Phi+.",
                  "statevector", bell_reference) for name in config["cases"]]
    reports = []
    for strategy in config["strategies"]:
        runs = []
        for task in tasks:
            # A fresh transcript per task keeps unused replies out of the next trial.
            backend = ReplayBackend(config["candidates"][name] for name in config["cases"][task.id])
            run = evaluate_benchmark([task], backend, strategy, config["max_attempts"],
                                     config_path.parent / config["public_contracts"])
            runs.extend(run["records"])
        reports.append({"strategy": strategy, "records": runs})
    return {"fixture": "scripted-replay-v1", "seed": config["seed"], "runs": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
