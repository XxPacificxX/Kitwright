"""Run the multi-model feedback study and summarise it.

The first paper rests on one model in one deterministic run. This script
repeats the evaluation across several local models, several sampling seeds and
several kinds of feedback, so the follow-up paper can report rates with
uncertainty instead of a single trajectory.

Conditions (each one a full pass over the selected tasks):

  structured-one-shot      structured JSON circuit, no feedback
  structured-execution     structured, repair from execution diagnostics only
  structured-mathematical  structured, repair from the public contract's
                           numerical checks (oracle specification; see
                           tools/make_public_contracts.py)
  legacy-review            the original Python agent with the model's own
                           VERDICT (reproduces the first paper; also yields the
                           legacy one-shot score). Runs model-written Python:
                           only use it in a disposable VM or container.
  legacy-predict           the original Python agent, where the script declares
                           expected probabilities and the harness compares them

Usage (Ollama running locally, models pulled):

    python tools/make_public_contracts.py results/contracts
    python tools/run_study.py run --models qwen2.5-coder:7b qwen2.5:7b phi4-mini llama3.2:3b \\
        --seeds 0 1 2 --temperature 0.7 --out results/study
    python tools/run_study.py summary results/study

Every (model, condition, seed) cell is written as soon as it finishes, and a
rerun skips finished cells, so the study can be stopped and resumed. Legacy
conditions are skipped unless --trusted-legacy-code is given.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STRUCTURED = {"structured-one-shot": "one-shot", "structured-execution": "execution",
              "structured-mathematical": "mathematical"}
LEGACY = {"legacy-review": "review", "legacy-predict": "predict"}
CONDITIONS = tuple(STRUCTURED) + tuple(LEGACY)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def default_backend(model: str, seed: int, temperature: float, host: str):
    from ketwright.backends import OllamaBackend

    return OllamaBackend(model=model, host=host, temperature=temperature, seed=seed, timeout=900.0)


def run_cell(condition: str, tasks: list, backend, out: Path, max_attempts: int, contracts: Path | None) -> dict:
    """Run one condition and return per-task pass/fail records in a common format."""
    if condition in STRUCTURED:
        from ketwright.experiment import evaluate_benchmark

        strategy = STRUCTURED[condition]
        result = evaluate_benchmark(tasks, backend, strategy, 1 if strategy == "one-shot" else max_attempts,
                                    contracts if strategy == "mathematical" else None)
        (out / "structured-results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        records = [{"task_id": r["task_id"], "initial": r["initial_passed"], "final": r["final_passed"],
                    "accepted": r["status"] == "verified", "calls": r["inference_calls"]}
                   for r in result["records"]]
    else:
        from ketwright.evaluate import run_eval

        raw = run_eval(tasks, backend, max_attempts, out, resume=True, mode=LEGACY[condition])
        records = [{"task_id": r["task_id"], "initial": r["one_shot_pass"], "final": r["final_pass"],
                    "accepted": r["status"] == "verified", "calls": r["usage"]["calls"]} for r in raw]
    return {"condition": condition, "records": records}


def cmd_run(args: argparse.Namespace, make_backend: Callable = default_backend) -> int:
    from ketwright.tasks import select_tasks

    tasks = select_tasks(split=args.split, limit=args.limit)
    if "structured-mathematical" in args.conditions and not (args.contracts and args.contracts.is_dir()):
        sys.exit("structured-mathematical needs --contracts (run tools/make_public_contracts.py first)")
    for model in args.models:
        for seed in args.seeds:
            for condition in args.conditions:
                if condition in LEGACY and not args.trusted_legacy_code:
                    print(f"skip {condition}: legacy conditions run model-written Python; "
                          "pass --trusted-legacy-code inside a disposable VM")
                    continue
                cell = args.out / slug(model) / condition / f"seed{seed}"
                done = cell / "cell.json"
                if done.exists():
                    print(f"done earlier: {model} {condition} seed {seed}")
                    continue
                cell.mkdir(parents=True, exist_ok=True)
                print(f"running: {model} {condition} seed {seed} ({len(tasks)} tasks)", flush=True)
                backend = make_backend(model, seed, args.temperature, args.host)
                result = run_cell(condition, tasks, backend, cell, args.max_attempts, args.contracts)
                result.update(model=model, seed=seed, temperature=args.temperature)
                done.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


def load_cells(root: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*/*/seed*/cell.json"))]


def summarise(cells: list[dict]) -> dict[str, Any]:
    rows = []
    groups: dict[tuple[str, str], list[dict]] = {}
    for c in cells:
        groups.setdefault((c["model"], c["condition"]), []).append(c)
    for (model, condition), cs in sorted(groups.items()):
        n = sum(len(c["records"]) for c in cs)
        k = sum(r["final"] for c in cs for r in c["records"])
        acc = [r for c in cs for r in c["records"] if r["accepted"]]
        lo, hi = wilson(k, n)
        rows.append({"model": model, "condition": condition, "seeds": len(cs), "task_runs": n,
                     "pass_rate": k / n if n else None, "ci95": [lo, hi],
                     "per_seed_passes": [sum(r["final"] for r in c["records"]) for c in cs],
                     "accepted": len(acc),
                     "accept_precision": (sum(r["final"] for r in acc) / len(acc)) if acc else None,
                     "calls_per_task": sum(r["calls"] for c in cs for r in c["records"]) / n if n else None})
    paired = []
    for model in sorted({c["model"] for c in cells}):
        base = {(c["seed"], r["task_id"]): r["final"] for c in cells
                if c["model"] == model and c["condition"] == "structured-one-shot" for r in c["records"]}
        for condition in CONDITIONS[1:]:
            other = {(c["seed"], r["task_id"]): r["final"] for c in cells
                     if c["model"] == model and c["condition"] == condition for r in c["records"]}
            keys = base.keys() & other.keys()
            if not keys:
                continue
            b = sum(base[x] and not other[x] for x in keys)
            c_ = sum(other[x] and not base[x] for x in keys)
            paired.append({"model": model, "vs_one_shot": condition, "pairs": len(keys),
                           "only_one_shot": b, "only_condition": c_, "mcnemar_p": mcnemar_exact(b, c_)})
    return {"rows": rows, "paired": paired,
            "note": "Wilson intervals pool task-seed runs and ignore clustering by task; McNemar pairs "
                    "the same task and seed. Treat p-values across many comparisons with care."}


def cmd_summary(args: argparse.Namespace) -> int:
    s = summarise(load_cells(args.root))
    (args.root / "summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
    print("| Model | Condition | Seeds | Pass rate (95% CI) | Per-seed passes | Accept precision | Calls/task |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in s["rows"]:
        prec = "n/a" if r["accept_precision"] is None else f"{r['accept_precision']:.0%}"
        print(f"| {r['model']} | {r['condition']} | {r['seeds']} | {r['pass_rate']:.0%} "
              f"({r['ci95'][0]:.0%}-{r['ci95'][1]:.0%}) | {r['per_seed_passes']} | {prec} | "
              f"{r['calls_per_task']:.2f} |")
    if s["paired"]:
        print("\n| Model | Condition vs structured one-shot | Pairs | Only one-shot | Only condition | McNemar p |")
        print("| --- | --- | --- | --- | --- | --- |")
        for p in s["paired"]:
            print(f"| {p['model']} | {p['vs_one_shot']} | {p['pairs']} | {p['only_one_shot']} | "
                  f"{p['only_condition']} | {p['mcnemar_p']:.3f} |")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the study (resumable)")
    r.add_argument("--models", nargs="+", default=["qwen2.5-coder:7b"])
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(STRUCTURED))
    r.add_argument("--max-attempts", type=int, default=4)
    r.add_argument("--contracts", type=Path, help="directory from tools/make_public_contracts.py")
    r.add_argument("--split", choices=["dev", "test"])
    r.add_argument("--limit", type=int)
    r.add_argument("--host", default="http://localhost:11434")
    r.add_argument("--out", type=Path, default=ROOT / "results" / "study")
    r.add_argument("--trusted-legacy-code", action="store_true")
    s = sub.add_parser("summary", help="summarise finished cells")
    s.add_argument("root", type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_run(args) if args.command == "run" else cmd_summary(args)


if __name__ == "__main__":
    raise SystemExit(main())
