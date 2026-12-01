"""CLI adapters for the structured path."""

import json
from pathlib import Path

from ketwright.circuit import Circuit, read_json_text
from ketwright.structured import contract_text, solve
from ketwright.worker import verify_isolated

_EXIT = {"verified": 0, "failed": 1, "unverifiable": 3}


def add_verify_parser(sub):
    parser = sub.add_parser("verify", help="verify a JSON circuit offline")
    parser.add_argument("circuit", type=Path)
    parser.add_argument("--contract", type=Path, help="public verification contract JSON")


def verify_file(args):
    circuit = Circuit.parse(read_json_text(args.circuit))
    contract = contract_text(read_json_text(args.contract)) if args.contract else None
    report = verify_isolated(circuit, contract)
    print(json.dumps(report, indent=2))
    return _EXIT[report["status"]]


def run_safe(args, make_backend):
    contract = read_json_text(args.contract) if args.contract else None
    result = solve(" ".join(args.task), make_backend(args), contract, strategy=args.strategy,
                   max_attempts=args.max_rounds)
    data = result.final.to_json() if result.final else None
    if data is not None and args.save:
        args.save.write_text(data + "\n", encoding="utf-8")
    if args.quiet:
        if data is not None:
            print(data)
    else:
        print(json.dumps({
            "status": result.status, "reason": result.reason, "inference_calls": result.inference_calls,
            "usage": result.usage.to_dict(),
            "attempts": [{"category": a.category, "status": a.status, "seconds": a.seconds}
                         for a in result.attempts],
            "verification": result.report,
            "circuit": json.loads(data) if data else None,
        }, indent=2))
    return _EXIT[result.status]
