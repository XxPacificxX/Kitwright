"""Generate and repair bounded circuit data using a public verification contract."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from time import perf_counter

from ketwright.backends import Backend, BackendError, Usage
from ketwright.circuit import Circuit, GATES, InputError, MAX_DEPTH, MAX_GATES, MAX_QUBITS, integer
from ketwright.verification import parse_contract
from ketwright.worker import WorkerError, verify_isolated

STRATEGIES = ("one-shot", "execution", "mathematical", "adaptive", "multi-agent")
MAX_ATTEMPTS = 8
LOG = logging.getLogger(__name__)
SYSTEM = (
    'Return one JSON object and nothing else: {"qubits":2,"gates":[{"gate":"h","qubits":[0]},'
    '{"gate":"cx","qubits":[0,1]}]}. Use ordered zero-based wire indices, Qiskit bit order '
    '(q0 is the least significant bit), and params arrays for real angles in radians. '
    f'Gate names and (wire count, parameter count): {json.dumps(GATES)}. '
    f'Limits: {MAX_QUBITS} qubits, {MAX_GATES} gates, {MAX_DEPTH} layers. '
    'No measurements, custom gates, code, or extra fields. A circuit starts in the all-zero state.'
)


@dataclass
class Attempt:
    category: str
    status: str
    seconds: float
    report: dict | None = None
    circuit: Circuit | None = None


@dataclass
class SolveResult:
    status: str = "unverifiable"
    reason: str = "attempt_limit"
    attempts: list[Attempt] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    inference_calls: int = 0
    final: Circuit | None = None
    report: dict | None = None


def contract_text(raw: str | bytes | None) -> str | None:
    if raw is None:
        return None
    parse_contract(raw)
    return raw.decode("utf-8") if isinstance(raw, bytes) else raw


def _send(result, conversation, prompt):
    result.inference_calls += 1
    try:
        reply = conversation.send(prompt)
    except BackendError:
        result.reason = "backend_error"
        return None
    result.usage += reply.usage
    if reply.stop_reason == "refusal":
        result.reason = "refusal"
        return None
    return reply.text


def _feedback(attempt: Attempt, detail: str, strategy: str) -> str:
    if attempt.category != "mathematical":
        return f"Correct the {attempt.category} issue: {detail}. Return a complete circuit."
    if strategy == "execution":
        return "Circuit execution succeeded. Re-read the task, and supply a new complete candidate."
    checks = [check for check in attempt.report["checks"] if check["status"] != "verified"]
    return "Repair the circuit using this public-contract feedback: " + json.dumps(checks)


def solve(task: str, backend: Backend, raw_contract: str | bytes | None = None, *,
          strategy: str = "adaptive", max_attempts: int = 4, reviewer: Backend | None = None) -> SolveResult:
    if type(task) is not str or not task.strip() or len(task) > 4000:
        raise InputError("task must contain 1 to 4000 characters")
    if strategy not in STRATEGIES:
        raise InputError("unknown repair strategy")
    integer(max_attempts, 1, MAX_ATTEMPTS, "max_attempts")
    contract = contract_text(raw_contract)
    result = SolveResult()
    prompt = task
    conversation = backend.new_conversation(SYSTEM)
    seen = set()
    reset_used = False
    attempts = 1 if strategy == "one-shot" else max_attempts
    for index in range(attempts):
        text = _send(result, conversation, prompt)
        if text is None:
            break
        started = perf_counter()
        detail = ""
        try:
            candidate = Circuit.parse(text)
            fingerprint = candidate.fingerprint()
            if fingerprint in seen:
                raise InputError("candidate structure has already been evaluated", "stagnation")
            seen.add(fingerprint)
            report = verify_isolated(candidate, contract)
            status = report["status"]
            category = {"verified": "verified", "failed": "mathematical",
                        "unverifiable": "verification"}[status]
            attempt = Attempt(category, status, perf_counter() - started, report, candidate)
            result.final, result.report, result.status = candidate, report, status
        except InputError as exc:
            detail = str(exc)
            attempt = Attempt(exc.category, "failed", perf_counter() - started)
        except WorkerError as exc:
            detail = str(exc)
            attempt = Attempt("runtime", "unverifiable", perf_counter() - started)
        result.attempts.append(attempt)
        LOG.info("circuit_attempt", extra={
            "attempt_number": index + 1, "category": attempt.category,
            "verification_status": attempt.status, "elapsed_seconds": attempt.seconds,
            "gate_count": attempt.report["gate_count"] if attempt.report else None,
            "circuit_depth": attempt.report["depth"] if attempt.report else None,
        })
        if attempt.category in {"verified", "verification"}:
            result.reason = "verified" if attempt.category == "verified" else "no_verdict"
            break
        if index == attempts - 1:
            break
        prompt = _feedback(attempt, detail, strategy)
        if attempt.category == "stagnation":
            if reset_used or strategy not in {"adaptive", "multi-agent"}:
                result.reason = "stagnation"
                break
            reset_used = True
            conversation = backend.new_conversation(SYSTEM)
            prompt = f"{task}\nThe previous construction repeated. Start with a different gate sequence."
        elif strategy == "multi-agent" and attempt.category == "mathematical":
            # Reviewer can propose one new candidate. It cannot decide acceptance.
            conversation = (reviewer or backend).new_conversation(SYSTEM)
            prompt = f"{task}\nCandidate: {attempt.circuit.to_json()}\n{prompt}"
    if result.final is None and any(a.status == "failed" for a in result.attempts):
        result.status = "failed"
    return result
