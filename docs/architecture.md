# Structured generation and verification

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

The candidate vocabulary is defined in [circuit.py](../ketwright/circuit.py). A candidate is a JSON object with `qubits` and `gates`. Every gate supplies `gate`, ordered `qubits`, and an optional `params` array. Parameterized gates require an angle in radians. The input state is all zeros. Basis labels are written `q[n-1] ... q[0]`, so wire zero is the least significant bit. The format rejects extraneous fields, duplicate JSON keys, invalid numbers, unsupported operations, and over-budget circuits.

A contract is a separate JSON object with `qubits` and one to eight `checks`. Every supplied check is required. A check failure takes precedence over an unsupported check.

| Kind | Required fields | Meaning |
| --- | --- | --- |
| `state` | `amplitudes` | Sparse map of bit strings to `[real, imaginary]`. The test uses `1 - abs(inner_product)^2`. |
| `probabilities` | `distribution` | Sparse basis-probability map. The test uses total variation distance. |
| `unitary` | `reference` | A circuit object on the same wires. Compare dense operators using the maximum absolute entry error after aligning global phase. |
| `symbolic` | `reference` | Parameter-free circuit on the same wires. Use exact SymPy arithmetic and compare operators up to global phase. |
| `entanglement` | `partition`, `min_linear_entropy` | Verify the requested bipartition of the pure output. The check uses one minus the squared Schmidt weights summed over the partition. |
| `constraints` | One or more of `allowed_gates`, `max_gates`, `max_depth` | Check construction constraints. Depth is the longest sequence of dependency layers on intersecting wires. |

Numeric checks accept `tolerance` from `1e-12` to `1e-2`; the default is `1e-8`. State and probability references must be normalized within `1e-10`. Exact comparison supports up to three qubits and 24 gates per circuit with the `symbolic` installation extra. Dense numerical unitary comparison supports up to five qubits. Check coverage is set by the contract author. A probability contract leaves relative phase unconstrained, and a gate-count-only contract verifies the count alone.

The verifier applies native NumPy matrices directly to the selected tensor axes. It obtains state and unitary results without Qiskit. Tests compare all supported gate matrices and generated circuits against Qiskit. The CLI calls the verifier in a bounded worker and reports its status, numerical metrics and execution cost. The trusted library API also exposes an in-process verifier for local use.

The experiment harness grades after the model loop. The original private checker has its own Qiskit execution, references, thresholds, and seeded sampling. The grading result cannot affect retry decisions. Public contracts should be independently authored and frozen before model trials. The scripted experiment exercises the plumbing with deliberately chosen responses. For model comparisons, hold the backend, model digest, seed, task split, timeout, gate vocabulary, and public contracts fixed. Report nonrepresentable tasks separately and treat the historical Python baseline as a separate system with a wider circuit language.

The default Ollama seed is 0 and temperature is 0. The example config uses deterministic scripted replies. For a live study, record the model digest, provider settings, environment, split, and whether the reviewer is separate from the generator.
