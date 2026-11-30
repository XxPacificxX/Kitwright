"""Predict-then-compare: the model's own prediction vs. the simulator (no model calls)."""

import pytest
from qiskit import QuantumCircuit

from ketwright.agent import FIRST_PROMPT, NO_CODE_PROMPT, SYSTEM_PROMPT, solve
from ketwright.predict import actual_distribution, check_prediction, normalize_expected
from ketwright.sandbox import run_code
from tests.helpers import GHZ3, ScriptedBackend, fence, inprocess_run

GHZ_EXPECTED = 'expected = {"000": 0.5, "111": 0.5}\n'
GHZ_BROKEN = """
from qiskit import QuantumCircuit
qc = QuantumCircuit(3)
qc.h(0)
qc.cx(0, 1)
"""


def ghz():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    return qc


# --------------------------------------------------------------------------- parsing

def test_flat_prediction_means_the_all_zeros_input():
    assert normalize_expected({"000": 0.5, "111": 0.5}, 3) == {"000": {"000": 0.5, "111": 0.5}}


def test_nested_prediction_and_spaces_in_keys():
    out = normalize_expected({"0 1": {"1 1": 1}}, 2)
    assert out == {"01": {"11": 1.0}}


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({}, "non-empty dict"),
        ([0.5, 0.5], "non-empty dict"),
        ({"0": {"0": 1.0}}, "bitstring of 3 bits"),
        ({"000": {"abc": 1.0}}, "not a bitstring"),
        ({"000": {"000": -0.1}}, ">= 0"),
    ],
)
def test_bad_predictions_get_a_clear_message(raw, message):
    with pytest.raises(ValueError, match=message):
        normalize_expected(raw, 3)


# --------------------------------------------------------------------------- comparing

def test_correct_prediction_matches():
    check = check_prediction(ghz(), {"000": 0.5, "111": 0.5})
    assert check.matched and check.rows[0].distance < 1e-9


def test_wrong_circuit_is_a_mismatch_with_both_distributions_shown():
    broken = QuantumCircuit(3)
    broken.h(0)
    broken.cx(0, 1)
    check = check_prediction(broken, {"000": 0.5, "111": 0.5})
    assert not check.matched
    report = check.report()
    assert "MISMATCH" in report and "you predicted" in report and "'011'" in report


def test_inputs_are_prepared_before_the_circuit():
    cx = QuantumCircuit(2)
    cx.cx(0, 1)
    assert actual_distribution(cx, "01") == pytest.approx({"11": 1.0})
    good = {"00": {"00": 1}, "01": {"11": 1}, "10": {"10": 1}, "11": {"01": 1}}
    assert check_prediction(cx, good).matched
    swapped = {"00": {"00": 1}, "01": {"01": 1}}
    assert not check_prediction(cx, swapped).matched


def test_measured_circuits_compare_counts_over_classical_bits():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    assert check_prediction(qc, {"00": 0.5, "11": 0.5}).matched
    assert not check_prediction(qc, {"01": 0.5, "10": 0.5}).matched


def test_small_probability_errors_are_tolerated():
    assert check_prediction(ghz(), {"000": 0.45, "111": 0.55}).matched


def test_missing_or_unreadable_prediction_is_reported():
    assert "did not define `expected`" in check_prediction(ghz(), None).report()
    assert "could not be read" in check_prediction(ghz(), None, "`expected` could not be read: x").report()


def test_runner_returns_the_scripts_prediction():
    result = run_code(GHZ3 + GHZ_EXPECTED)
    assert result.ok and result.expected == {"000": 0.5, "111": 0.5}
    bad = run_code(GHZ3 + "expected = {'000': 'half'}\n")
    assert bad.ok and bad.expected is None and "could not be read" in bad.expected_error


def test_sums_that_are_not_one_are_rejected():
    check = check_prediction(ghz(), {"000": 1.0, "111": 1.0})
    assert not check.matched and "add up to 2.000" in check.error


# --------------------------------------------------------------------------- the loop

def run_predict(*replies, max_rounds=4):
    backend = ScriptedBackend(list(replies))
    result = solve("Prepare a 3-qubit GHZ state.", backend, max_rounds=max_rounds, run=inprocess_run,
                   mode="predict")
    return result, backend.conversations[0]


PREDICTION = fence(GHZ_EXPECTED)


def test_first_turn_is_identical_to_review_mode():
    _, conv = run_predict(fence(GHZ3), PREDICTION)
    assert conv.system == SYSTEM_PROMPT
    assert conv.received[0] == FIRST_PROMPT.format(task="Prepare a 3-qubit GHZ state.")


def test_prediction_is_requested_before_any_output_is_shown():
    result, conv = run_predict(fence(GHZ3), PREDICTION)
    request = conv.received[1]
    assert "Before you see what it produces" in request
    assert "Final statevector" not in request  # no simulator output leaks into the request
    assert result.status == "verified" and len(result.attempts) == 1 and result.usage.calls == 2
    assert result.final.prediction.matched and result.final.expected == {"000": 0.5, "111": 0.5}


def test_mismatch_keeps_the_prediction_and_accepts_the_fix():
    result, conv = run_predict(fence(GHZ_BROKEN), PREDICTION, fence(GHZ3))
    assert "does not do what you predicted" in conv.received[2] and "MISMATCH" in conv.received[2]
    assert result.status == "verified" and len(result.attempts) == 2
    assert not result.attempts[0].prediction.matched and result.attempts[1].prediction.matched


def test_a_script_can_revise_the_prediction():
    wrong = fence('expected = {"000": 0.5, "001": 0.5}\n')
    result, conv = run_predict(fence(GHZ3), wrong, fence(GHZ3 + GHZ_EXPECTED))
    assert not result.attempts[0].prediction.matched
    assert result.status == "verified" and result.attempts[1].expected == {"000": 0.5, "111": 0.5}


def test_invalid_prediction_is_sent_back():
    result, conv = run_predict(fence(GHZ3), fence('expected = {"000": 1.0, "111": 1.0}\n'), PREDICTION)
    assert "problem with your prediction" in conv.received[2] and "add up to 2.000" in conv.received[2]
    assert result.status == "verified" and len(result.attempts) == 1


def test_crash_gets_fixed_before_any_prediction_is_requested():
    result, conv = run_predict(fence("qc = undefined_name"), fence(GHZ3), PREDICTION)
    assert "Your script failed" in conv.received[1]
    assert "Before you see what it produces" in conv.received[2]
    assert result.status == "verified" and len(result.attempts) == 2


def test_reply_without_code_gets_a_nudge():
    result, conv = run_predict("Let me think.", fence(GHZ3), PREDICTION)
    assert conv.received[1] == NO_CODE_PROMPT
    assert result.one_shot is None and result.status == "verified"


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        solve("x", ScriptedBackend([]), mode="vibes")


def test_a_prediction_that_zeros_stay_zeros_is_rejected_as_uninformative():
    check = check_prediction(ghz(), {"000": 1.0})
    assert not check.matched and "empty circuit" in check.error
    final_measure = QuantumCircuit(3)
    final_measure.cx(0, 1)
    final_measure.measure_all()  # final measurements do not make it more informative
    assert "empty circuit" in check_prediction(final_measure, {"000": 1.0}).error
    feed_forward = QuantumCircuit(1, 1)
    feed_forward.measure(0, 0)
    with feed_forward.if_test((feed_forward.clbits[0], 1)):
        feed_forward.x(0)
    assert check_prediction(feed_forward, {"0": 1.0}).matched  # allowed once the circuit is not unitary


def test_rescaling_is_available_as_a_fallback():
    check = check_prediction(ghz(), {"000": 1.0, "111": 1.0}, rescale=True)
    assert check.matched and "rescaled" in check.rows[0].note


def test_repeated_bad_sums_are_rescaled_instead_of_looping():
    bad = fence('expected = {"000": 1.0, "111": 1.0}')
    result, conv = run_predict(fence(GHZ3), bad, bad)
    assert result.status == "verified" and result.usage.calls == 3


def test_a_model_that_never_gives_a_usable_prediction_stops():
    useless = fence('expected = {"000": 1.0}')
    result, conv = run_predict(fence(GHZ3), useless, useless, useless)
    assert result.status == "no_prediction" and result.usage.calls == 4
