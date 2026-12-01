# Kitwright verification-driven upgrade

December 1, 2026 · Technical report

Baseline commit `9f2167583ecbe4620b85ffecbea4e19077aa2eab`

## Executive summary

Kitwright now defaults to a structured circuit language with independent mathematical acceptance. The model proposes a circuit and may repair it using selected public diagnostics. A fixed verifier determines whether the circuit satisfies the supplied contract. The original study, archived results, 50-task corpus, reference circuits, private grading code, and Python agent remain in the repository.

| Validation | Observed result |
| --- | --- |
| Original suite at the baseline commit | 148 passed |
| Upgraded suite | 222 passed |
| Historical reference circuits | 50/50 passed |
| Offline Bell example | 4/4 public checks passed |
| Paid or live model traffic | 0 requests |

The replay demonstrates that the acceptance decision depends on contract coverage. A constraint on gate count can pass while the candidate fails a separate state check. No live-model accuracy or speedup estimate was produced.

## Original architecture and audit findings

The historical agent accepted model-generated Python, ran it in a subprocess, deserialized QPY, and supplied observations to the model. In review mode, the model decided whether to stop. The subprocess inherited account privileges and most environment settings. Its timeout and temporary working directory gave process separation. Long output, provider responses, and returned files could consume host resources.

The archived run measured execution success at 31/50 one-shot and 40/50 with review feedback. Private task accuracy was 11/50 and 12/50. The paper reports exact McNemar p = 1.0, with 19 wrong answers among 30 model declarations of success. The reported stall on repeated code motivated structured duplicate detection. These historical measurements remain archived and were not collected again.

## Updated architecture

1. The generator returns JSON. The parser enforces an allowlist of 20 gates, strict fields and arity, unique indices, valid numbers, and bounds on bytes, wire count, depth, and gates.
2. A separate worker applies fixed gate matrices and evaluates operator-supplied contracts. The structured CLI never invokes the legacy Python runner for a model reply.
3. The agent classifies syntax, validation, resource, runtime, mathematical, verification, and stagnation outcomes. The hard cap is eight candidate calls. Adaptive repair can start one fresh conversation after a duplicate. Multi-agent repair uses a separate review conversation and a shared call budget.
4. The historical evaluator independently grades the structured candidate after generation. Its private criteria never enter generation or repair. The circuit can be exported to Qiskit for inspection and offline evaluation.

Attempts record elapsed time, inference calls, circuit depth and gate count. CLI output and experiment records are structured. No contract yields an unverifiable result even if the circuit runs. The public outcome states are verified, failed, and unverifiable.

## Mathematical verification

| Check | Method |
| --- | --- |
| Statevector | Squared normalized state overlap from the all-zero input |
| Unitary | Maximum absolute entry error after aligning global phase |
| Probabilities | Total variation distance on the ordered computational basis |
| Entanglement | Linear entropy of a reduced state from Schmidt weights |
| Construction | Allowed gates, total count, and dependency depth |
| Symbolic | Exact global-phase equivalence with SymPy for parameter-free circuits |

Numerical tolerances are validated from 1e-12 to 1e-2, with a default of 1e-8. A circuit can contain up to 10 qubits. Dense operators are capped at five qubits. Exact comparisons are capped at three qubits and 24 gates per circuit. The structured schema uses Qiskit's convention that q0 is the least-significant basis bit.

The Bell example measured state fidelity 1.0, total variation distance about 1.11e-16, and bipartite linear entropy about 0.5. Its two-gate, depth-two circuit met the public construction limits. Property-based cross-validation covers 80 deterministic examples, and individual tests compare every gate against Qiskit. Negative tests distinguish global and relative phase, reject product states for an entanglement criterion, and exercise invalid numeric or over-budget inputs.

## Security boundary and mitigations

The model output has no executable instructions, callable names outside the gate allowlist, arbitrary filenames, or network destinations. The worker runs with a reduced environment, single-thread numerical settings, and a 10-second wall deadline. The Linux worker sets a 6-second CPU limit and 768 MiB address-space limit. Windows and macOS rely on static complexity bounds and the wall deadline. The CLI bounds inference retries and limits Ollama response size. The Ollama transport accepts explicit HTTP(S) endpoints and disables redirects and ambient proxies.

Native legacy mode requires explicit opt-in and retains host account access. The legacy subprocess now uses an environment allowlist, keeps bounded Python-level output, discards direct subprocess output, and caps returned JSON and QPY size. An offline Docker recipe applies external network, memory, CPU, filesystem and process bounds with no host directory mounts. Its diagnostics remain untrusted. A disposable VM is the recommended boundary for hostile scripts or a full legacy experiment.

The threat model also covers incomplete contracts, model-provider data handling, and benchmark contamination through training data. Automated CI covers the original and structured tests, offline reference checks, tracked-source secret scanning, dependency auditing and static analysis. The intentional dynamic execution in the legacy runner is outside the maintained-path Bandit gate.

## Test environment and methodology

Validation ran on Windows x86-64 with CPython 3.12.14, Qiskit 2.6.2, Aer 0.18.4, NumPy 2.5.5, SymPy 1.14.0 and Hypothesis 6.135.1. Local Windows Application Control blocked a native extension in the newer Hypothesis wheel, so local tests used the earlier pure-Python release. The project lock preserves the normal dependency resolution used for CI. Offline tests use scripted backends.

The final local suite had zero failures and zero skipped tests. An intermediate full run exposed a Windows traceback failure after the legacy environment was reduced. The traceback formatter was fixed and the suite rerun. The dependency audit reported no known vulnerabilities for the exported runtime pins with the symbolic extra. Bandit reported zero findings at the configured medium severity and confidence thresholds. The tracked-source secret scan reported zero findings.

Docker execution and Linux-specific resource enforcement could not be exercised on this Windows host. The workflow adds Linux and Windows test jobs. The full original benchmark was not rerun with a model.

## Scripted strategy replay and performance

The replay uses a strict state contract, a weak construction-only contract, and a task with no public contract. The strict transcript proposes a wrong circuit twice before the correct Bell circuit. Counts below are scripted calls across all three tasks.

| Strategy | Strict case | Total calls | Private passes | False acceptances |
| --- | --- | --- | --- | --- |
| One-shot | Failed | 3 | 1/3 | 1 |
| Execution feedback | Failed | 4 | 1/3 | 1 |
| Mathematical feedback | Failed | 4 | 1/3 | 1 |
| Adaptive | Verified | 5 | 2/3 | 1 |
| Multi-agent | Verified | 5 | 2/3 | 1 |

The weak contract produced all five false acceptances. All 15 trials produced a valid circuit. The no-contract case passed private grading but remained publicly unverifiable in every strategy. Adaptive and multi-agent strategies reached the third scripted candidate after resetting the conversation. These outcomes establish the expected control flow for the chosen transcripts.

A 12-iteration local timing check for the Bell contract measured a 0.39 ms median in process and a 951.11 ms median through a fresh worker. This spot check included process and dependency startup on a shared Windows environment. The in-process range was 0.28 to 2.85 ms and the worker range was 503.52 to 2784.62 ms. No comparable latency or throughput improvement over the historical system was measured.

## Limitations and next research steps

The verifier covers small coherent circuits. Mid-circuit measurement, classical control, noise, hardware backends, and general symbolic parameters remain outside the structured language. Verification scope is limited to the chosen public checks. GitHub CI, the Docker isolation recipe, and kernel-level resource behavior still need confirmation where they were not exercised locally.

Prioritize independent public contract authoring and a pre-registered supported subset of the benchmark. Run paired live-model trials with fixed digests, seeds, and public contracts. Publish uncertainty and include false acceptance and unrepresentable-task rates. Then measure worker startup cost under a controlled load and profile ways to reduce it while retaining the resource boundary.

## Reproduce

Run from the repository root with Python 3.11+ and uv 0.12.18.

~~~bash
uv sync --locked --extra dev
uv run --no-sync python -m pytest -q
uv run --no-sync python -m kitwright check-refs
uv run --no-sync python -m kitwright verify examples/bell.json --contract examples/bell-contract.json
uv run --no-sync python -m tools.replay_strategies examples/replay-config.json
~~~

Replayed outcomes are deterministic. Timing varies with the host. See [architecture](../docs/architecture.md), the [threat model](../THREAT_MODEL.md), the [legacy execution guidance](../SECURITY.md), and the [replay data](../results/structured-replay/results.json).
