# Changelog

## 0.2.0 - 2026-12-16

- Paper rewritten in LaTeX (`paper/main.tex`) for arXiv submission: numbered sections, typeset
  formulas, a wider related-work section (CRITIC, LEVER, self-verification limits, LLM judges,
  Qiskit Code Assistant, QCircuitBench, verifiable-reward post-training), contamination added to
  the threats to validity, and an appendix table generated from the archived run.
- `tools/run_study.py` runs the multi-model, multi-seed feedback study (structured one-shot,
  execution and mathematical feedback, plus the legacy review and predict agents) and summarises
  it with Wilson intervals and paired exact McNemar tests.
- `tools/make_public_contracts.py` writes public state contracts for the 19 state-preparation tasks.
- `tools/make_arxiv_bundle.py` builds a self-contained arXiv tarball.


- Default CLI generation and evaluation use bounded JSON circuits and independent public contracts.
- Add offline verification, canonical duplicate detection, five repair strategies, and structured metrics.
- Retain historical Python evaluation behind explicit CLI opt-in and add offline container replay guidance.
- Add independent numerical checks, small exact unitary checks, and deterministic Qiskit cross-validation.
- Add dependency auditing, static analysis, tracked-source secret scanning, and reproducibility materials.
