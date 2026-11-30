"""The Kitwright agent: write Qiskit code, run it, read the result, fix it.

The loop only ever sees what the circuit *does* (errors, statevector,
basis-state action, sampled counts). It never sees the hidden evaluation
checks, so "self-correcting" here means correcting from its own reading of
the execution report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from ketwright.backends import Backend, BackendError, Usage
from ketwright.observe import describe
from ketwright.predict import MAX_INVALID_PREDICTIONS, PredictionCheck, check_prediction
from ketwright.sandbox import RunResult, run_code

# The prompt keeps the project's original spelling ("Ketwright") on purpose: the
# published results in results/ were produced with exactly this text.
SYSTEM_PROMPT = """You are Ketwright, an expert quantum software engineer. You turn plain-English quantum computing tasks into correct Qiskit code.

How to answer
- Reply with one ```python code block that holds a complete, self-contained script.
- The script must define a top-level variable `qc`: the final qiskit.QuantumCircuit.
- Target Qiskit 2.x. Do not run simulators, call IBM services, plot, read or write files, or use the network. The harness simulates `qc` for you and reports back.
- Bind every circuit parameter to a number.
- Add measurements only when the task asks for them.

Conventions (the tasks use them too)
- Qubit 0 is the least significant bit. A ket or bitstring such as |110> or '110' lists q2 q1 q0 from left to right, so '110' means q2=1, q1=1, q0=0, and the basis-state index is sum(q_i * 2**i).
- Measurement count keys list classical bits from the highest index (left) down to bit 0 (right).
- Global phase does not matter unless the task says it does.

Qiskit 2.x reminders
- `execute`, `qiskit.Aer`, `qiskit.algorithms`, `QuantumCircuit.cnot`/`toffoli`/`mct` and `c_if` no longer exist.
- Use qc.cx, qc.ccx, qc.mcx(controls, target), qc.cp, qc.rzz, and `with qc.if_test((clbit, 1)):` for classical feed-forward.
- Library pieces that work: QFTGate, StatePreparation, MCXGate, UnitaryGate and grover_operator() from qiskit.circuit.library."""

FIRST_PROMPT = "Task: {task}\n\nWrite the Qiskit script."

REVIEW_PROMPT = """Here is what happened when your script ran (attempt {n} of {max}):

{report}

Check this result against the task step by step: number of qubits, which qubit is which, the bit order of measured results, signs and phases, and probabilities.
- If the circuit does exactly what the task asks, reply with the single line: VERDICT: DONE
- Otherwise, say in one or two sentences what is wrong, then give the complete corrected script in one ```python block."""

FAILED_PROMPT = """Your script failed (attempt {n} of {max}):

{report}

Fix the problem and reply with the complete corrected script in one ```python block."""

NO_CODE_PROMPT = ("I could not find a ```python code block in your reply. Reply with the complete script "
                  "in one ```python block that defines `qc`.")

DONE_BUT_FAILED_PROMPT = ("The last script failed, so the task is not done yet. Reply with the complete "
                          "corrected script in one ```python block.")

# --- predict-then-compare mode ------------------------------------------------
# The first turn is identical to review mode, so both modes start from the same
# answer. Once a script runs, the model is asked, before it sees any output, to
# predict from the task what a correct circuit must produce. The harness compares;
# a match ends the loop, so the model never grades its own result by reading numbers.

PREDICT_REQUEST_PROMPT = """Your script ran (attempt {n} of {max}). Before you see what it produces, write down what a correct solution to the task must produce.

Work it out from the task statement, step by step, not from your code: a prediction copied from the code cannot catch the code's mistakes.

Reply with one ```python block that defines only a dict named `expected`:
- For a circuit that starts from |0...0>: outcome bitstring -> probability, e.g. expected = {{"00": 0.5, "11": 0.5}}
- Outcomes cover all qubits (highest qubit on the left) when the circuit has no measurements, or the classical bits (counts order, highest bit on the left) when it measures.
- If the task asks for a gate, oracle or other unitary rather than a state, map at least 3 different input basis states to their outcome probabilities, e.g. for a CNOT with control q0 and target q1: expected = {{"00": {{"00": 1.0}}, "01": {{"11": 1.0}}, "10": {{"10": 1.0}}}}
- The probabilities for each input must add up to 1."""

PREDICT_INVALID_PROMPT = """There is a problem with your prediction: {problem}

Reply with one ```python block that defines only the corrected dict `expected`, worked out from the task. The probabilities for each input must add up to 1."""

PREDICT_MISMATCH_PROMPT = """Here is what your script does (attempt {n} of {max}):

{report}

{check}

The circuit does not do what you predicted from the task. Work out which one is wrong: the circuit, the prediction, or both.
- Reply with the complete corrected script in one ```python block.
- If your prediction was wrong, define the corrected `expected` in that script too; otherwise leave `expected` out and your prediction stays as it is."""

MODES = ("review", "predict")

_FENCE = re.compile(r"```[ \t]*(?:python3|python|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)
_OPEN_FENCE = re.compile(r"```[ \t]*(?:python3|python|py)?[ \t]*\r?\n", re.I)
_DEFINES_QC = re.compile(r"^qc\s*(?::[^=\n]+)?=", re.M)
_DONE = re.compile(r"VERDICT:\s*DONE", re.I)


def extract_code(text: str) -> str | None:
    """Return the script from a reply: the last fenced block that defines `qc`, else the last block."""
    blocks = [b.strip() for b in _FENCE.findall(text) if b.strip()]
    if not blocks:
        # A reply cut off by the token limit can have an opening fence and no closing one.
        opens = list(_OPEN_FENCE.finditer(text))
        if not opens:
            return None
        tail = text[opens[-1].end():].strip()
        return tail or None
    with_qc = [b for b in blocks if _DEFINES_QC.search(b)]
    return (with_qc or blocks)[-1]


def says_done(text: str) -> bool:
    return bool(_DONE.search(text))


@dataclass
class Attempt:
    number: int  # 1-based attempt (round) number
    call: int  # which model call produced this code (1 = the first reply)
    code: str
    run: RunResult
    report: str
    prediction: PredictionCheck | None = None  # predict mode: how this attempt compared with the prediction
    expected: Any = None  # predict mode: the prediction it was compared with


@dataclass
class AgentResult:
    task: str
    attempts: list[Attempt]
    status: str  # verified | out_of_rounds | out_of_calls | no_prediction | refused | error
    usage: Usage
    first_call_usage: Usage
    error: str | None = None
    transcript: list[dict[str, str]] = field(default_factory=list)

    @property
    def final(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def one_shot(self) -> Attempt | None:
        """The code from the very first reply, i.e. what a no-feedback agent would return."""
        if self.attempts and self.attempts[0].call == 1:
            return self.attempts[0]
        return None


EventHandler = Callable[[str, dict[str, Any]], None]


class _Session:
    """Shared bookkeeping for both loops: calls, usage, transcript, stop status."""

    def __init__(self, backend: Backend, task: str, max_rounds: int, emit: EventHandler):
        self.conversation = backend.new_conversation(SYSTEM_PROMPT)
        self.task = task
        self.max_rounds = max_rounds
        self.emit = emit
        self.attempts: list[Attempt] = []
        self.transcript: list[dict[str, str]] = []
        self.usage = Usage()
        self.first_usage = Usage()
        self.status = "out_of_calls"
        self.error: str | None = None
        self.calls = 0

    def send(self, message: str):
        """One model call. Returns the reply, or None when the loop must stop."""
        self.calls += 1
        self.transcript.append({"role": "user", "text": message})
        try:
            reply = self.conversation.send(message)
        except BackendError as exc:
            if exc.fatal:
                raise
            self.status, self.error = "error", str(exc)
            return None
        self.usage = self.usage + reply.usage
        if self.calls == 1:
            self.first_usage = reply.usage
        self.transcript.append({"role": "assistant", "text": reply.text})
        self.emit("reply", {"call": self.calls, "text": reply.text, "usage": reply.usage})
        if reply.stop_reason == "refusal":
            self.status = "refused"
            return None
        return reply

    def add_attempt(self, code: str, result: RunResult) -> Attempt:
        attempt = Attempt(len(self.attempts) + 1, self.calls, code, result, describe(result))
        self.attempts.append(attempt)
        return attempt

    def result(self) -> AgentResult:
        return AgentResult(self.task, self.attempts, self.status, self.usage, self.first_usage, self.error,
                           self.transcript)


def solve(
    task: str,
    backend: Backend,
    max_rounds: int = 4,
    run: Callable[[str], RunResult] = run_code,
    on_event: EventHandler | None = None,
    mode: str = "review",
) -> AgentResult:
    """Run the write -> execute -> check -> fix loop for one task.

    mode="review": the model reads the execution report and says DONE or fixes its code.
    mode="predict": once a script runs, the model predicts from the task what a correct
    circuit must produce; the harness compares and stops on a match, so the model never
    grades its own result. Both modes send the same first message.

    `max_rounds` caps the number of code attempts; `max_rounds=1` is plain one-shot.
    Raises BackendError only for fatal backend problems (bad key, unknown model).
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r} (use {', '.join(MODES)})")
    session = _Session(backend, task, max_rounds, on_event or (lambda kind, payload: None))
    if mode == "predict":
        _predict_loop(session, run)
    else:
        _review_loop(session, run)
    return session.result()


def _review_loop(s: _Session, run: Callable[[str], RunResult]) -> None:
    message = FIRST_PROMPT.format(task=s.task)
    while s.calls < 2 * s.max_rounds + 1:
        reply = s.send(message)
        if reply is None:
            return
        code = extract_code(reply.text)
        last = s.attempts[-1] if s.attempts else None
        repeated = last is not None and code is not None and code.strip() == last.code.strip()
        if code is None or (repeated and says_done(reply.text)):
            if last is not None and says_done(reply.text):
                if last.run.ok:
                    s.status = "verified"
                    return
                message = DONE_BUT_FAILED_PROMPT
            else:
                message = NO_CODE_PROMPT
            continue

        attempt = s.add_attempt(code, run(code))
        s.emit("attempt", {"attempt": attempt})
        if len(s.attempts) >= s.max_rounds:
            s.status = "out_of_rounds"
            return
        template = REVIEW_PROMPT if attempt.run.ok else FAILED_PROMPT
        message = template.format(n=attempt.number, max=s.max_rounds, report=attempt.report)


def _predict_loop(s: _Session, run: Callable[[str], RunResult]) -> None:
    message = FIRST_PROMPT.format(task=s.task)
    expected: Any = None  # the current prediction
    rescale = False  # set once the model has failed to make its probabilities add up to 1
    awaiting_prediction = False
    invalid = 0  # invalid replies to the current prediction request
    current: Attempt | None = None  # the latest attempt that ran

    def compare(attempt: Attempt) -> str | None:
        """Compare `attempt` with the prediction; stop on a match. Returns the next message, if any."""
        check = check_prediction(attempt.run.circuit, expected, rescale=rescale)
        attempt.prediction, attempt.expected = check, expected
        if check.matched:
            s.status = "verified"
            return None
        if len(s.attempts) >= s.max_rounds:
            s.status = "out_of_rounds"
            return None
        return PREDICT_MISMATCH_PROMPT.format(n=attempt.number, max=s.max_rounds, report=attempt.report,
                                              check=check.report())

    while s.calls < 3 * s.max_rounds + 1:
        reply = s.send(message)
        if reply is None:
            return
        block = extract_code(reply.text)

        if awaiting_prediction:
            candidate: Any = None
            if block is None:
                problem = "no ```python block that defines `expected` was found."
            else:
                parsed = run(block)  # only `expected` is used; anything else in the block is ignored
                candidate = parsed.expected
                problem = parsed.expected_error or (
                    "the block did not define `expected`." if candidate is None else None)
            if problem is None:
                # After one failed fix, rescale probabilities that do not add up to 1 rather than ask again.
                problem = check_prediction(current.run.circuit, candidate, rescale=invalid >= 1).error
            if problem:
                invalid += 1
                if invalid > MAX_INVALID_PREDICTIONS:
                    s.status = "no_prediction"
                    return
                message = PREDICT_INVALID_PROMPT.format(problem=problem)
                continue
            expected, rescale, awaiting_prediction = candidate, invalid >= 1, False
            message = compare(current)
            s.emit("attempt", {"attempt": current})
            if message is None:
                return
            continue

        if block is None:
            message = NO_CODE_PROMPT
            continue
        attempt = s.add_attempt(block, run(block))
        if not attempt.run.ok:
            s.emit("attempt", {"attempt": attempt})
            if len(s.attempts) >= s.max_rounds:
                s.status = "out_of_rounds"
                return
            message = FAILED_PROMPT.format(n=attempt.number, max=s.max_rounds, report=attempt.report)
            continue
        current = attempt
        if attempt.run.expected is not None or attempt.run.expected_error:
            # The script revised the prediction itself.
            problem = attempt.run.expected_error or check_prediction(
                attempt.run.circuit, attempt.run.expected, rescale=rescale).error
            if problem:
                awaiting_prediction, invalid = True, 1
                message = PREDICT_INVALID_PROMPT.format(problem=problem)
                continue
            expected = attempt.run.expected
        if expected is None:
            awaiting_prediction, invalid = True, 0
            message = PREDICT_REQUEST_PROMPT.format(n=attempt.number, max=s.max_rounds)
            continue
        message = compare(attempt)
        s.emit("attempt", {"attempt": attempt})
        if message is None:
            return
