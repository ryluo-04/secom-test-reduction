"""Checks for escape_rate and overkill_rate, with expected values worked out by hand."""
import numpy as np
import pytest

from src.evaluate import escape_rate, overkill_rate

# 4 fails then 5 passes. The model misses 1 fail and flags 2 passes.
Y_TRUE = [1, 1, 1, 1, 0, 0, 0, 0, 0]
Y_PRED = [1, 1, 1, 0, 1, 1, 0, 0, 0]


def test_escape_rate_is_missed_fails_over_all_fails():
    assert escape_rate(Y_TRUE, Y_PRED) == pytest.approx(1 / 4)


def test_overkill_rate_is_flagged_passes_over_all_passes():
    assert overkill_rate(Y_TRUE, Y_PRED) == pytest.approx(2 / 5)


def test_perfect_predictions_have_no_errors():
    assert escape_rate(Y_TRUE, Y_TRUE) == 0
    assert overkill_rate(Y_TRUE, Y_TRUE) == 0


def test_calling_everything_a_pass_misses_every_fail():
    all_pass = np.zeros(9, dtype=int)
    assert escape_rate(Y_TRUE, all_pass) == 1
    assert overkill_rate(Y_TRUE, all_pass) == 0


def test_calling_everything_a_fail_flags_every_pass():
    all_fail = np.ones(9, dtype=int)
    assert escape_rate(Y_TRUE, all_fail) == 0
    assert overkill_rate(Y_TRUE, all_fail) == 1


def test_true_false_predictions_work():
    # the notebooks pass proba >= cutoff, which is True/False
    pred = np.array([0.9, 0.2, 0.6, 0.1]) >= 0.5   # [True, False, True, False]
    assert escape_rate([1, 1, 0, 0], pred) == pytest.approx(1 / 2)
    assert overkill_rate([1, 1, 0, 0], pred) == pytest.approx(1 / 2)


def test_no_fails_or_no_passes_is_an_error():
    with pytest.raises(ValueError):
        escape_rate([0, 0], [0, 1])
    with pytest.raises(ValueError):
        overkill_rate([1, 1], [0, 1])


@pytest.mark.parametrize("rate", [escape_rate, overkill_rate])
@pytest.mark.parametrize("y_true, y_pred", [
    ([1, 1, 0], [0.1, 0.2, 0.1]),   # probabilities instead of 0/1 calls
    ([1, 1, -1], [-1, -1, -1]),     # raw SECOM labels
    ([1, 0, np.nan], [0, 0, 0]),    # missing label
])
def test_values_other_than_0_and_1_are_an_error(rate, y_true, y_pred):
    with pytest.raises(ValueError):
        rate(y_true, y_pred)
