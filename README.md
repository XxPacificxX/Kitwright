<p align="center">
  <img src="docs/brand/kitwright-mark.svg" width="112" alt="Kitwright logo: a quantum ket |k⟩">
</p>

<h1 align="center">Kitwright</h1>

<p align="center"><b>Plain-English quantum tasks in, checked Qiskit circuits out.</b></p>

<p align="center">
  <a href="https://github.com/XxPacificxX/Kitwright/actions/workflows/quality.yml"><img alt="quality" src="https://github.com/XxPacificxX/Kitwright/actions/workflows/quality.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab">
  <img alt="Qiskit 2.x" src="https://img.shields.io/badge/qiskit-2.x-6929c4">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
  <a href="docs/kitwright-paper.pdf"><img alt="Paper (PDF)" src="https://img.shields.io/badge/paper-PDF-b31b1b"></a>
  <a href="CITATION.cff"><img alt="Cite this repository" src="https://img.shields.io/badge/cite-CITATION.cff-blue"></a>
</p>

Kitwright generates bounded quantum circuits from natural-language tasks. The default mode accepts structured circuit data and checks operator-supplied mathematical criteria independently of the model. Valid candidates can be converted to Qiskit. Offline verification requires no model.

**Paper:** [Execution Feedback Fixes Crashes, Not Physics](docs/kitwright-paper.pdf) is a 10-page write-up (LaTeX source in `paper/`) of the first full evaluation. It covers the method, results, failure analysis and threats to validity.

## Quick start

Use Python 3.11 or later from the repository root.

~~~bash
python -m pip install -e ".[dev,symbolic]"
python -m kitwright verify examples/bell.json --contract examples/bell-contract.json
python -m pytest
~~~

To generate a circuit with a local model, start Ollama, pull `qwen2.5-coder:7b`, and run:

~~~bash
python -m kitwright run "Prepare the Bell state Phi+ on two qubits" --contract examples/bell-contract.json --save bell-result.json
~~~

A result is `verified` when every check passes, `failed` when a check fails or no valid candidate can be produced, and `unverifiable` when criteria or supported methods are missing. Exit codes are 0, 1, and 3 respectively. CLI input errors and standalone worker failures return 2. Saved candidates retain their reported status in the terminal output. `--quiet` emits only circuit JSON, so use the exit code when scripting.

See the [format and architecture](docs/architecture.md), [security guidance](SECURITY.md), and [upgrade report](reports/KITWRIGHT_UPGRADE_REPORT.md).

## Architecture

~~~mermaid
flowchart LR
  T[Task] --> M[Model conversation]
  M --> P[Strict JSON parser]
  P --> W[Resource-limited verification worker]
  C[Operator public contract] --> W
  W --> R[Status and check metrics]
  R -->|Selected public diagnostics| M
  P --> Q[Qiskit conversion]
  Q -->|After generation| H[Private benchmark grader]
~~~

The model proposes a circuit as JSON. A strict parser rejects anything outside the bounded gate
vocabulary, and a separate worker checks the candidate against an operator-written contract
(state, probabilities, unitary, exact symbolic, entanglement or construction constraints)
without Qiskit and without running model-written code. Only selected public diagnostics go back
to the model for repair. The private benchmark grader runs after generation, so it can never
steer a retry.

| Module | Role |
| --- | --- |
| [`structured.py`](ketwright/structured.py) | Generation and repair loop against a public contract. |
| [`circuit.py`](ketwright/circuit.py) | Strict, non-executable circuit format and conversion to Qiskit. |
| [`verification.py`](ketwright/verification.py) | Independent numerical and exact checks of contracts. |
| [`worker.py`](ketwright/worker.py) | Wall-clock bounded execution of the data-only verifier. |
| [`backends.py`](ketwright/backends.py) | Local models through Ollama, or Claude through the Anthropic API. |
| [`experiment.py`](ketwright/experiment.py), [`checks.py`](ketwright/checks.py) | Benchmark grading kept outside the generation loop. |
| [`cli.py`](ketwright/cli.py) | `python -m kitwright` commands. |

The [format and architecture guide](docs/architecture.md) specifies the circuit and contract
schema, tolerances and reproducibility settings.

## Historical Python baseline

The following transcript and research results describe the pre-upgrade Python baseline. To reproduce the baseline with the current CLI, use `--mode review --trusted-legacy-code` in an isolated environment. See [legacy execution guidance](SECURITY.md#running-legacy-python).

```text
$ python -m kitwright run "prepare a 5-qubit GHZ state"
--- attempt 1 ---
from qiskit import QuantumCircuit

qc = QuantumCircuit(5)
qc.h(0)
for qubit in range(1, 5):
    qc.cx(0, qubit)
qc.measure_all()
--- execution report ---
The script ran and defined `qc`.
Circuit: 5 qubits, 5 classical bits, depth 6.
Final statevector from |0...0> (final measurements ignored; kets are |q4...q0>):
  +0.7071 |00000>  (p=0.5000)
  +0.7071 |11111>  (p=0.5000)
Measurement counts from 2000 shots (keys: highest classical bit on the left):
  '11111': 1031
  '00000': 969

--- model ---
VERDICT: DONE

Result: the agent checked its own result and declared it done after 1 attempt(s).
```

### Historical agent architecture

```mermaid
flowchart LR
    T[Task in plain English] --> W[LLM writes a Qiskit script]
    W --> R[Run it in a separate Python process]
    R --> O[Execution report:<br/>errors, statevector,<br/>basis-state action, counts]
    O --> V{LLM reviews the report}
    V -- "VERDICT: DONE" --> F[Final circuit]
    V -- corrected script --> R
```

1. **Write.** The model gets a short system prompt: define a `QuantumCircuit` named `qc`, follow Qiskit's bit-ordering conventions, and avoid APIs that Qiskit 2.x removed.
2. **Run.** The script runs in a child Python process with a timeout, a temporary working directory and an environment with API keys removed ([`sandbox.py`](ketwright/sandbox.py)). The circuit comes back through QPY.
3. **Observe.** [`observe.py`](ketwright/observe.py) describes what the circuit *does*: the traceback if it crashed, the final statevector, the action on every basis state for small unitaries, and sampled measurement counts.
4. **Review and fix.** The model compares that report with the task. It either replies `VERDICT: DONE` or sends a corrected script. The loop stops at the round limit (4 by default).

The agent never sees the evaluation checks. It corrects itself only from its own reading of the execution report.

### Historical evaluation

[`tasks.py`](ketwright/tasks.py) holds 50 tasks in four groups. Each has a hidden check in [`checks.py`](ketwright/checks.py):

| Category | Tasks | Check |
|---|---|---|
| State preparation (Bell, GHZ, W, Dicke, cluster, Bloch angles, ...) | 15 | Final statevector fidelity >= 1 - 1e-6 against a reference (global phase ignored, final measurements stripped) |
| Unitaries and gate synthesis (QFT, inverse QFT, Toffoli from Clifford+T, iSWAP from CNOTs, oracles, ZZ evolution, a Trotter step, ...) | 16 | Unitary equivalence up to global phase; some tasks also restrict the gate set, and custom gates are inspected recursively |
| Algorithms with measurement (Grover, Bernstein-Vazirani, Deutsch-Jozsa, teleportation with feed-forward, QPE, Simon, swap test, ...) | 14 | 4000 seeded Aer shots, then either a minimum probability for the right answer or a total-variation bound against the target distribution |
| Applications (QAOA, amplitude and angle encoding, bit-flip and phase-flip codes) | 5 | Statevector, or the reduced state of the data qubit when ancillas are allowed |

The checks are tested both ways. Every task has a known-good solution that must pass. Plausible wrong answers must fail: reversed bit order, a QFT without its final swaps, an `RZZ` angle off by a factor of two, too few Grover iterations, teleportation without corrections, a forbidden gate hidden inside a custom gate, and extra measured bits.

**One-shot vs self-correcting.** Each task is run once. The first reply is scored as the one-shot baseline: it is exactly what a no-feedback agent with the same prompt would return, since decoding is deterministic. The code the agent finishes with is scored as self-correcting. The harness also records tokens, model time, cost and how often the agent's own `DONE` verdict was wrong.

### Historical results

The first full run used a local model, `qwen2.5-coder:7b` (7.6B parameters, 4-bit), through Ollama on a laptop CPU with no GPU. It ran at temperature 0 with up to 4 attempts per task. Every task's attempts, grades and full transcript are in [`results/ollama-qwen2.5-coder-7b/`](results/ollama-qwen2.5-coder-7b/).

| | One-shot | Self-correcting |
|---|---|---|
| **Pass rate** | **11/50 (22%, 95% CI 13-35%)** | **12/50 (24%, 95% CI 14-37%)** |
| Scripts that run without error | 31/50 | 40/50 |
| Model calls per task | 1.00 | 2.92 |
| Input tokens per task | 459 | 3,032 |
| Output tokens per task | 136 | 388 |
| Model time per task | 28.5 s | 101.8 s |
| Cost per task | $0 (local) | $0 (local) |

| Category | Tasks | One-shot | Self-correcting |
|---|---|---|---|
| State preparation | 15 | 6 | 7 |
| Unitaries and gate synthesis | 16 | 2 | 2 |
| Algorithms with measurement | 14 | 2 | 2 |
| Applications | 5 | 1 | 1 |

What the run shows:

- **Self-correction fixes crashes, not physics.** Scripts that ran rose from 31 to 40 of 50, mostly through fixes to invented imports (`from qiskit.circuit import H`, `CNOT` from the gate library) and type errors. Circuits that ran but did the wrong thing were almost never repaired. The pass rate moved from 22% to 24%: 1 task fixed, 0 broken. That is not a significant difference (exact McNemar p = 1.0).
- **The self-check is overconfident.** The model declared `VERDICT: DONE` on 30 tasks, and 19 of those were wrong, even though the execution report showed the problem. Examples:
  - It accepted Grover with P(101) = 0.77, one iteration short.
  - It accepted teleportation with the X and Z corrections attached to the wrong bits, where the report showed Bob's qubit at 50/50 instead of 75/25.
  - It accepted a Phi+ Bell state when asked for Psi-.
- **It gets stuck.** In 15 of the 20 tasks that used all 4 attempts, the model sent the same script on every retry after its first fix.
- **Where it succeeds and fails.** It gets textbook one-liners right: Bell Phi+, GHZ, uniform superposition, basis states, |+i>, SWAP from CNOTs, Fredkin, a QRNG, a half adder, angle encoding. It misses anything that needs a calculation, such as exact angles, QFT phases, Grover iteration counts, QPE bit order, and decompositions into a restricted gate set.

The full run took about 1.5 hours of CPU time.

## Structured experiments

The historical corpus, private grading logic, paper, and archived runs remain available. The new evaluator scores structured candidates after generation. Supply independent public contracts in a directory of `<task-id>.json` files to enable verification-guided repair for those tasks.

~~~bash
python -m kitwright tasks
python -m kitwright check-refs
python -m kitwright eval --split dev --limit 5 --strategy adaptive --out results/scratch-structured
python -m kitwright report results/ollama-qwen2.5-coder-7b
python -m tools.replay_strategies examples/replay-config.json
~~~

Strategies are `one-shot`, `execution`, `mathematical`, `adaptive`, and `multi-agent`. The multi-agent strategy uses a separate conversation for repair and can accept a reviewer backend in the Python API. `eval` without public contracts measures candidate availability and private grades without authorizing mathematical acceptance. Historical replay uses the original JSONL report format. Structured evaluation writes a separate JSON file and refuses to overwrite an existing result.

The default Ollama endpoint is local. To use Anthropic, supply credentials through the environment or supported account authentication and pass `--backend anthropic --yes` for `run`. Historical and structured `eval` prompt interactively before billed requests unless `--yes` is supplied. The bundled tests and replay use zero inference traffic.

The structured schema covers small coherent circuits. Mid-circuit measurements, classical control, noise, pulse operations, and arbitrary state initialization remain outside this schema. The two module entry points `kitwright` and `ketwright` remain aliases.

## Citing

If you use Kitwright or its benchmark, please cite the paper. GitHub's **Cite this
repository** button (from [`CITATION.cff`](CITATION.cff)) gives APA and BibTeX entries.

```bibtex
@misc{koppelmann2026kitwright,
  author       = {Koppelmann, Michael},
  title        = {Execution Feedback Fixes Crashes, Not Physics: A Self-Correcting
                  LLM Agent for Qiskit Code Generation},
  year         = {2026},
  howpublished = {\url{https://github.com/XxPacificxX/Kitwright}},
  note         = {Version 0.2.0}
}
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and tests, [SECURITY.md](SECURITY.md) and the
[threat model](THREAT_MODEL.md) for how generated code is handled, and the
[code of conduct](CODE_OF_CONDUCT.md).

## License

MIT. See [LICENSE](LICENSE).
