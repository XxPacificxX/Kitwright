"""Command line: `python -m kitwright <command>` (or `python -m ketwright`).

  run "prepare a 5-qubit GHZ state"   solve one task and print each attempt
  eval [--limit N | --ids a,b]        run the evaluation set
  report results/<run>                 re-print a run's summary
  tasks                                list the evaluation tasks
  check-refs                           grade every reference solution (no model calls)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from ketwright.backends import BackendError, make_backend
from ketwright.circuit import InputError, integer, number
from ketwright.safe_cli import add_verify_parser, run_safe, verify_file
from ketwright.structured import STRATEGIES
from ketwright.worker import WorkerError


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _add_backend_args(p: argparse.ArgumentParser, *, default_mode: str) -> None:
    p.add_argument("--backend", choices=["ollama", "anthropic"], default="ollama",
                   help="ollama (local, default) or anthropic (Claude API, billed)")
    p.add_argument("--model", help="model name (default: qwen2.5-coder:7b for ollama, claude-opus-5-5 for anthropic)")
    p.add_argument("--max-rounds", type=int, default=4, help="maximum code attempts per task (1 = one-shot)")
    p.add_argument("--mode", choices=["safe", "review", "predict"], default=default_mode,
                   help="safe: data-only circuits; review: legacy model verdict; predict: legacy script declares "
                        "probabilities and the harness compares them with the simulator")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"],
                   help="Claude effort level (anthropic backend only)")
    p.add_argument("--host", default="http://localhost:11434", help="Ollama server URL")
    p.add_argument("--num-ctx", type=int, default=16384, help="Ollama context window in tokens")
    p.add_argument("--trusted-legacy-code", action="store_true",
                   help="allow legacy Python with the invoking account's permissions")
    p.add_argument("--request-timeout", type=float, help="backend timeout in seconds (safe default: 60)")
    p.add_argument("--strategy", choices=STRATEGIES, default="adaptive")


def _backend(args: argparse.Namespace):
    safe = args.mode == "safe"
    options = {"effort": args.effort, "host": args.host, "num_ctx": args.num_ctx, "strict_limits": safe}
    if args.request_timeout is not None or safe:
        timeout = 60 if args.request_timeout is None else args.request_timeout
        options["timeout"] = number(timeout, 1, 900, "request timeout")
    integer(args.num_ctx, 512, 65536, "Ollama context")
    return make_backend(args.backend, args.model, **options)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kitwright", description="Plain-English quantum tasks -> checked Qiskit code.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="solve one task")
    p_run.add_argument("task", nargs="+", help="the task in plain English")
    p_run.add_argument("--save", type=Path, help="write the final JSON circuit or legacy script")
    p_run.add_argument("--quiet", action="store_true", help="print only the final JSON circuit or legacy script")
    p_run.add_argument("--contract", type=Path, help="public verification contract JSON")
    p_run.add_argument("--yes", action="store_true", help="authorize billed model requests")
    _add_backend_args(p_run, default_mode="safe")
    add_verify_parser(sub)

    p_eval = sub.add_parser("eval", help="run the evaluation set")
    p_eval.add_argument("--ids", help="comma-separated task ids")
    p_eval.add_argument("--category", help="only tasks in this category")
    p_eval.add_argument("--split", choices=["dev", "test"], help="only the dev (20) or held-out test (30) tasks")
    p_eval.add_argument("--limit", type=int, help="only the first N selected tasks")
    p_eval.add_argument("--out", type=Path, help="output directory (default: results/<backend>-<model>)")
    p_eval.add_argument("--resume", action="store_true", help="continue an interrupted run in --out")
    p_eval.add_argument("--yes", action="store_true", help="skip the cost confirmation for paid backends")
    p_eval.add_argument("--public-contracts", type=Path, help="directory of public <task-id>.json contracts")
    _add_backend_args(p_eval, default_mode="safe")

    p_report = sub.add_parser("report", help="print the summary of a finished run")
    p_report.add_argument("path", type=Path, help="a run directory or its results.jsonl")
    p_report.add_argument("--split", choices=["dev", "test"], help="summarize only the dev or test tasks")

    p_compare = sub.add_parser("compare", help="compare finished runs on the tasks they share")
    p_compare.add_argument("paths", type=Path, nargs="+", help="run directories (the first is the reference)")
    p_compare.add_argument("--split", choices=["dev", "test"], help="compare only the dev or test tasks")

    sub.add_parser("tasks", help="list the evaluation tasks")
    sub.add_parser("check-refs", help="grade every task's reference solution (no model calls)")
    return parser


def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    args = build_parser().parse_args(argv)
    try:
        return {
            "run": _cmd_run,
            "verify": verify_file,
            "eval": _cmd_eval,
            "report": _cmd_report,
            "compare": _cmd_compare,
            "tasks": _cmd_tasks,
            "check-refs": _cmd_check_refs,
        }[args.command](args)
    except (BackendError, InputError, WorkerError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _require_legacy_opt_in(args: argparse.Namespace) -> None:
    if args.mode != "safe" and not args.trusted_legacy_code:
        raise InputError("legacy Python requires --trusted-legacy-code; isolate generated scripts externally")


def _cmd_run(args: argparse.Namespace) -> int:
    if args.backend == "anthropic" and not args.yes:
        raise InputError("Anthropic is billed; use --yes to authorize requests")
    _require_legacy_opt_in(args)
    if args.mode == "safe":
        return run_safe(args, _backend)
    if args.contract is not None:
        raise InputError("public contracts require safe mode")
    return _cmd_legacy_run(args)


def _cmd_legacy_run(args: argparse.Namespace) -> int:
    from ketwright.agent import solve

    task = " ".join(args.task)
    backend = _backend(args)
    if not args.quiet:
        print(f"Task: {task}\nBackend: {backend.name} / {backend.model}, up to {args.max_rounds} attempts\n")

    def show(kind: str, payload: dict) -> None:
        if args.quiet:
            return
        if kind == "attempt":
            a = payload["attempt"]
            print(f"--- attempt {a.number} ---\n{a.code}\n--- execution report ---\n{a.report}\n")
            if a.prediction is not None:
                print(f"{a.prediction.report()}\n")
        elif kind == "reply" and "```" not in payload["text"]:
            print(f"--- model ---\n{payload['text'].strip()}\n")

    result = solve(task, backend, max_rounds=args.max_rounds, on_event=show, mode=args.mode)
    final = result.final
    verified = (f"the circuit matched the agent's own prediction after {len(result.attempts)} attempt(s)"
                if args.mode == "predict" else
                f"the agent checked its own result and declared it done after {len(result.attempts)} attempt(s)")
    outcome = {
        "verified": verified,
        "out_of_rounds": f"stopped after {len(result.attempts)} attempts without a "
                         f"{'matching prediction' if args.mode == 'predict' else 'DONE verdict'}",
        "out_of_calls": "stopped: the model kept replying without usable code",
        "no_prediction": "stopped: the model could not give a valid prediction",
        "refused": "the model declined the request",
        "error": f"stopped on a backend error: {result.error}",
    }[result.status]
    u = result.usage
    if args.quiet:
        if final:
            print(final.code)
    else:
        print(f"Result: {outcome}.")
        cost = "" if backend.name == "ollama" else f", cost ${u.cost_usd:.4f}"
        print(f"Usage: {u.calls} model calls, {u.input_tokens:,} input / {u.output_tokens:,} output tokens, "
              f"{u.seconds:.0f} s model time{cost}.")
    if final and args.save:
        args.save.write_text(final.code + "\n", encoding="utf-8")
        if not args.quiet:
            print(f"Saved the final script to {args.save}")
    return 0 if final and final.run.ok else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    from ketwright.evaluate import estimate_anthropic_cost, render_markdown, run_eval, summarize
    from ketwright.tasks import select_tasks

    ids = [i.strip() for i in args.ids.split(",")] if args.ids else None
    tasks = select_tasks(ids=ids, category=args.category, limit=args.limit, split=args.split)
    if not tasks:
        print("No tasks selected.", file=sys.stderr)
        return 2

    if args.backend == "anthropic" and not args.yes:
        est = estimate_anthropic_cost(len(tasks), args.max_rounds)
        print(f"This runs {len(tasks)} tasks on the Claude API and is billed to your account.\n"
              f"Rough estimate: ~${est['typical_usd']:.2f} typical, up to ~${est['worst_usd']:.2f} if every task "
              f"uses all {args.max_rounds} attempts (assumptions in ketwright/evaluate.py).")
        if not sys.stdin.isatty() or input("Continue? [y/N] ").strip().lower() != "y":
            print("Cancelled. Pass --yes to skip this prompt.")
            return 1

    _require_legacy_opt_in(args)
    if args.mode == "safe":
        from ketwright.experiment import evaluate_benchmark

        if args.resume:
            raise InputError("structured evaluation does not support --resume")
        destination = args.out / "structured-results.json" if args.out else None
        if destination and destination.exists():
            raise InputError("structured results already exist at --out")
        payload = json.dumps(evaluate_benchmark(tasks, _backend(args), args.strategy, args.max_rounds,
                                               args.public_contracts), indent=2, allow_nan=False)
        if destination:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
        print(payload)
        return 0
    if args.public_contracts is not None:
        raise InputError("public contracts require safe mode")
    backend = _backend(args)
    name = f"{backend.name}-{backend.model}"
    if args.mode != "review":
        name += f"-{args.mode}"
    if args.split:
        name += f"-{args.split}"
    out = args.out or Path("results") / re.sub(r"[^A-Za-z0-9._-]+", "-", name)
    print(f"Evaluating {len(tasks)} tasks with {backend.name} / {backend.model} in {args.mode} mode, up to "
          f"{args.max_rounds} attempts each -> {out}")
    records = run_eval(tasks, backend, args.max_rounds, out, resume=args.resume, mode=args.mode)
    print()
    print(render_markdown(summarize(records)))
    return 0


def _load_records(path: Path, split: str | None) -> list[dict]:
    path = path / "results.jsonl" if path.is_dir() else path
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split:
        from ketwright.tasks import SPLITS

        keep = set(SPLITS[split])
        records = [r for r in records if r["task_id"] in keep]
    return records


def _cmd_report(args: argparse.Namespace) -> int:
    from ketwright.evaluate import render_markdown, summarize

    print(render_markdown(summarize(_load_records(args.path, args.split))))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from ketwright.evaluate import compare_runs

    runs = {(p.name if p.is_dir() else p.parent.name): _load_records(p, args.split) for p in args.paths}
    print(compare_runs(runs))
    return 0


def _cmd_tasks(args: argparse.Namespace) -> int:
    from ketwright.tasks import TASKS

    for t in TASKS:
        print(f"{t.id:32} {t.category:12} {t.kind:14} {t.prompt}")
    print(f"\n{len(TASKS)} tasks")
    return 0


def _cmd_check_refs(args: argparse.Namespace) -> int:
    from ketwright.checks import run_check
    from ketwright.tasks import TASKS

    failures = 0
    for t in TASKS:
        r = run_check(t, t.example())
        failures += not r.passed
        print(f"{'ok  ' if r.passed else 'FAIL'} {t.id:32} {r.detail}")
    print(f"\n{len(TASKS) - failures}/{len(TASKS)} reference solutions pass their checks")
    return 1 if failures else 0
