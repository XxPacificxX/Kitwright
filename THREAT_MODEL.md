# Threat model

Model responses and submitted circuit JSON are untrusted. Public contracts are operator-authored acceptance criteria. The packaged verifier, Python and native numerical libraries, model endpoint chosen by the operator, Docker runtime, and operating system are trusted dependencies. User-selected file paths remain command-line inputs and are never obtained from model responses.

| Threat | Mitigation | Residual risk |
| --- | --- | --- |
| Arbitrary code, shell commands, or dynamic gates | Closed JSON schema, fixed gate arity and numeric arguments, no generated Python, fixed worker executable | Defects in the Python or native dependency stack |
| Filesystem, credential, or network abuse by circuit data | No file, module, path, or endpoint fields in the format. The fixed worker gets a reduced environment. | Provider receives task text and, where used, derived public verification feedback |
| Resource exhaustion | 32 KiB per input, 10 qubits, 256 gates, depth 128, 5-qubit dense unitary, bounded exact work, single-thread numerical worker, 10-second worker timeout, eight candidate calls maximum | Linux enforces 6 CPU seconds and a 768 MiB address-space cap. Windows and macOS use static work bounds and the wall deadline. Inference socket timeouts depend on transport behavior. |
| Model declares a wrong answer correct | Independent verifier and explicit status for every public check | Weak or inappropriate contracts can accept candidates that fail private grading |
| Benchmark contamination | Model receives the task, candidate history, and selected public-check diagnostics. Private checks execute after generation. | Published benchmark content could already appear in training data |
| Legacy arbitrary-code execution | Explicit native opt-in, offline constrained container recipe, recommended VM for hostile input | Native legacy mode retains account access. The offline replay shares the Docker kernel or Docker VM boundary. |
| Disclosure through logs or artifacts | Structured logs use status, counts and timing; safe benchmark summaries omit prompt transcripts and private grade details | User-selected cloud endpoints may retain task content. Historical transcripts remain committed. |

The worker is a resource boundary for trusted verifier code. Host-specific process limits do not restrict what arbitrary Python could do. Treat a dependency supply-chain compromise and hostile native code as outside the data-only guarantee.
