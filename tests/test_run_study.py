"""The study runner: resumable cells, contract handling and the summary statistics."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from ketwright.backends import OllamaBackend

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_study", ROOT / "tools" / "run_study.py")
run_study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_study)

BELL = json.dumps({"qubits": 2, "gates": [{"gate": "h", "qubits": [0]}, {"gate": "cx", "qubits": [0, 1]}]})


def fake_backend(model, seed, temperature, host):
    def post(url, payload, timeout):
        return {"message": {"content": BELL}, "prompt_eval_count": 10, "eval_count": 5, "done_reason": "stop"}
    return OllamaBackend(model=model, seed=seed, temperature=temperature, post=post)


def test_statistics():
    assert run_study.mcnemar_exact(0, 0) == 1.0
    assert run_study.mcnemar_exact(0, 1) == 1.0
    assert abs(run_study.mcnemar_exact(0, 6) - 0.03125) < 1e-12
    lo, hi = run_study.wilson(11, 50)
    assert abs(lo - 0.1275) < 1e-3 and abs(hi - 0.3522) < 1e-3


def test_run_resume_and_summary(tmp_path, capsys):
    contracts = tmp_path / "contracts"
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_public_contracts.py"), str(contracts)],
                   check=True, capture_output=True)
    assert (contracts / "sp01_bell_phi_plus.json").exists()
    out = tmp_path / "study"
    argv = ["run", "--models", "fake", "--seeds", "0", "1", "--limit", "2", "--out", str(out),
            "--contracts", str(contracts)]
    args = run_study.build_parser().parse_args(argv)
    assert run_study.cmd_run(args, make_backend=fake_backend) == 0
    cells = run_study.load_cells(out)
    assert len(cells) == 6  # 3 structured conditions x 2 seeds
    first = {r["task_id"]: r["final"] for r in cells[0]["records"]}
    assert first["sp01_bell_phi_plus"] is True and first["sp02_bell_psi_minus"] is False

    def boom(*a):
        raise AssertionError("finished cells must not rerun")
    assert run_study.cmd_run(args, make_backend=boom) == 0

    s = run_study.summarise(cells)
    assert all(r["pass_rate"] == 0.5 for r in s["rows"])
    assert all(p["mcnemar_p"] == 1.0 for p in s["paired"])
    run_study.cmd_summary(run_study.build_parser().parse_args(["summary", str(out)]))
    assert "structured-mathematical" in capsys.readouterr().out


def test_legacy_conditions_need_opt_in(tmp_path, capsys):
    args = run_study.build_parser().parse_args(
        ["run", "--models", "fake", "--seeds", "0", "--limit", "1", "--out", str(tmp_path),
         "--conditions", "legacy-review"])
    run_study.cmd_run(args, make_backend=fake_backend)
    assert "skip legacy-review" in capsys.readouterr().out
    assert not list(tmp_path.glob("*/*/seed*/cell.json"))
