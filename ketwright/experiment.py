"""Keep historical evaluation criteria outside structured generation and repair."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from ketwright.backends import Backend
from ketwright.circuit import read_json_text
from ketwright.structured import solve

if TYPE_CHECKING:
    from ketwright.tasks import Task


def evaluate_benchmark(tasks: list[Task], backend: Backend, strategy: str, max_attempts: int,
                       public_contracts: Path | None = None) -> dict:
    from ketwright.checks import run_check

    records = []
    for task in tasks:
        contract = None
        if public_contracts is not None:
            path = public_contracts / f"{task.id}.json"
            if path.is_file():
                contract = read_json_text(path)
        started = perf_counter()
        result = solve(task.prompt, backend, contract, strategy=strategy, max_attempts=max_attempts)
        seconds = perf_counter() - started
        first = result.attempts[0].circuit if result.attempts else None
        first_grade = run_check(task, first.to_qiskit() if first else None)
        final_grade = run_check(task, result.final.to_qiskit() if result.final else None)
        records.append({
            "task_id": task.id, "public_contract": contract is not None,
            "status": result.status, "stop_reason": result.reason,
            "execution_success": result.final is not None, "inference_calls": result.inference_calls,
            "execution_seconds": sum(a.seconds for a in result.attempts), "solve_seconds": seconds,
            "initial_passed": first_grade.passed, "final_passed": final_grade.passed,
            "false_acceptance": result.status == "verified" and not final_grade.passed,
            "gate_count": len(result.final.gates) if result.final else None,
            "depth": result.final.depth if result.final else None,
            "attempt_categories": [a.category for a in result.attempts],
        })
    count = len(records)
    accepted = sum(r["status"] == "verified" for r in records)
    false_accepts = sum(r["false_acceptance"] for r in records)
    regressions = sum(r["initial_passed"] and not r["final_passed"] for r in records)
    corrections = sum(not r["initial_passed"] and r["final_passed"] for r in records)
    return {
        "backend": backend.name, "model": backend.model, "strategy": strategy, "max_attempts": max_attempts,
        "summary": {
            "tasks": count,
            "initial_passes": sum(r["initial_passed"] for r in records),
            "final_passes": sum(r["final_passed"] for r in records),
            "execution_successes": sum(r["execution_success"] for r in records),
            "verified_by_public_contract": accepted,
            "false_acceptances": false_accepts,
            "false_acceptance_rate_among_verified": false_accepts / accepted if accepted else None,
            "inference_calls": sum(r["inference_calls"] for r in records),
            "corrections": corrections, "regressions": regressions,
        },
        "records": records,
    }
