# Contributing

Install development dependencies with `python -m pip install -e ".[dev,symbolic]"` and run `python -m pytest`. Tests use scripted responses and require zero model traffic. CI uses the committed lockfile. To reproduce the locked environment, use uv 0.12.18 with `uv sync --locked --extra dev` and `uv run --no-sync python -m pytest`. For the historical reference suite run `python -m kitwright check-refs`.

Keep the original benchmark references and archived runs reproducible. Author public contracts from the task specification and keep private grading predicates outside prompts and repair logic. Document the model, weights or digest, environment, seed, task split, strategy, cost, and uncertainty for published experiments.

New gates need explicit schemas, numerical implementations, Qiskit equivalence tests, ordered-wire examples, and a review of resource bounds. For private security reports see [SECURITY.md](SECURITY.md).
