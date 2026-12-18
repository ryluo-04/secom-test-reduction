"""Checks for load_secom, run on a 3-run fixture with known answers."""
from pathlib import Path

import pandas as pd

from src.data import load_secom

FIXTURES = Path(__file__).parent / "fixtures"


def test_shapes():
    X, y, t = load_secom(FIXTURES)
    assert X.shape == (3, 4)
    assert len(y) == 3 and len(t) == 3


def test_missing_values_stay_nan():
    X, _, _ = load_secom(FIXTURES)
    assert X.isna().sum().sum() == 2


def test_labels_are_0_pass_1_fail():
    _, y, _ = load_secom(FIXTURES)
    assert y.tolist() == [0, 1, 0]


def test_timestamps_are_day_first():
    # "02/08/2008" is 2 August, not 8 February.
    _, _, t = load_secom(FIXTURES)
    assert t.iloc[2] == pd.Timestamp(2008, 8, 2, 9, 5)
