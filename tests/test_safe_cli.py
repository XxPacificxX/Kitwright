import json
from pathlib import Path

import pytest

from ketwright import cli
from ketwright.backends import Reply, Usage
from ketwright.experiment import evaluate_benchmark
from ketwright.structured import solve
from ketwright.tasks import TASKS_BY_ID

BELL = '{"qubits":2,"gates":[{"gate":"h","qubits":[0]},{"gate":"cx","qubits":[0,1]}]}'
WRONG_BELL = '{"qubits":2,"gates":[{"gate":"h","qubits":[0]}]}'
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CONTRACT = (EXAMPLES / "bell-contract.json").read_text(encoding="utf-8")


class Transcript:
    name = "scripted"
    model = "deterministic"

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.prompts = []
        self.sessions = 0

    def new_conversation(self, system):
        self.sessions += 1
        self.prompts.append(system)
        return self

    def send(self, prompt):
        self.prompts.append(prompt)
        return Reply(next(self.replies), Usage(calls=1))


def test_default_run_refuses_to_execute_python(monkeypatch, capsys, tmp_path):
    def forbid(*args, **kwargs):
        pytest.fail("legacy handler is outside the safe path")

    monkeypatch.setattr(cli, "_cmd_legacy_run", forbid)
    model = Transcript("print('untrusted candidate')", "VERDICT: DONE")
    monkeypatch.setattr(cli, "_backend", lambda _: model)
    assert cli.main(["run", "task", "--max-rounds", "2", "--save", str(tmp_path / "result")]) == 1
    assert not (tmp_path / "result").exists()
    assert [a["category"] for a in json.loads(capsys.readouterr().out)["attempts"]] == ["syntax", "syntax"]
    assert cli.main(["run", "task", "--mode", "review"]) == 2


def test_cli_verifies_offline_and_saves_structured_attempt(monkeypatch, capsys, tmp_path):
    circuit = EXAMPLES / "bell.json"
    contract = EXAMPLES / "bell-contract.json"
    assert cli.main(["verify", str(circuit), "--contract", str(contract)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"
    assert cli.main(["verify", str(circuit)]) == 3
    capsys.readouterr()
    monkeypatch.setattr(cli, "_backend", lambda args: Transcript(BELL))
    target = tmp_path / "result.json"
    assert cli.main(["run", "Bell state", "--contract", str(contract), "--save", str(target)]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["qubits"] == 2


@pytest.mark.parametrize("strategy,expected", [("one-shot", 1), ("execution", 2), ("mathematical", 2),
                                               ("adaptive", 2), ("multi-agent", 2)])
def test_supported_repair_strategies(strategy, expected):
    model = Transcript(WRONG_BELL, BELL)
    reviewer = Transcript(BELL)
    result = solve("Bell state", model, CONTRACT, strategy=strategy, max_attempts=4, reviewer=reviewer)
    assert result.inference_calls == expected
    assert result.status == ("failed" if strategy == "one-shot" else "verified")
    if strategy == "execution":
        assert "state fidelity" not in model.prompts[-1]
    if strategy in {"mathematical", "adaptive"}:
        assert "state fidelity" in model.prompts[-1]
    if strategy == "multi-agent":
        assert "state fidelity" in reviewer.prompts[-1] and reviewer.sessions == 1
    assert all("0.7071067811865476" not in p for p in model.prompts + reviewer.prompts)


def test_stagnation_resets_once_and_bounds_calls():
    model = Transcript(WRONG_BELL, " " + WRONG_BELL, WRONG_BELL)
    result = solve("Bell state", model, CONTRACT, max_attempts=8)
    assert result.reason == "stagnation"
    assert result.inference_calls == 3 and model.sessions == 2
    assert result.attempts[1].category == "stagnation"
    with pytest.raises(ValueError, match="max_attempts"):
        solve("Bell state", model, CONTRACT, max_attempts=9)


def test_missing_contract_and_paid_backend_boundaries(monkeypatch):
    assert solve("Bell state", Transcript(BELL)).status == "unverifiable"
    monkeypatch.setattr(cli, "_backend", lambda _: pytest.fail("unexpected provider construction"))
    assert cli.main(["run", "task", "--backend", "anthropic"]) == 2


def test_benchmark_keeps_private_grade_outside_model_prompts(monkeypatch, tmp_path):
    from ketwright.checks import CheckResult

    task = TASKS_BY_ID["sp03_ghz3"]
    model = Transcript('{"qubits":3,"gates":[]}')
    (tmp_path / f"{task.id}.json").write_text(
        '{"qubits":3,"checks":[{"kind":"constraints","max_gates":0}]}', encoding="utf-8")
    monkeypatch.setattr("ketwright.checks.run_check", lambda task, qc: CheckResult(False, "private grading detail"))
    output = evaluate_benchmark([task], model, "adaptive", 2, tmp_path)
    assert output["summary"]["false_acceptances"] == 1
    assert output["records"][0]["status"] == "verified"
    assert all("private grading detail" not in p for p in model.prompts)



def test_default_evaluation_writes_separate_results(monkeypatch, capsys, tmp_path):
    model = Transcript('{"qubits":3,"gates":[{"gate":"h","qubits":[0]},{"gate":"cx","qubits":[0,1]},'
                       '{"gate":"cx","qubits":[0,2]}]}')
    monkeypatch.setattr(cli, "_backend", lambda _: model)
    argv = ["eval", "--ids", "sp03_ghz3", "--out", str(tmp_path)]
    assert cli.main(argv) == 0
    results = json.loads((tmp_path / "structured-results.json").read_text(encoding="utf-8"))
    record = results["records"][0]
    assert record["status"] == "unverifiable" and record["final_passed"]
    assert record["inference_calls"] == 1
    assert cli.main(argv) == 2
    assert "already exist" in capsys.readouterr().err
