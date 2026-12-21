"""Checks for the column-dropping steps and TopK on small made-up data."""
import numpy as np
import pandas as pd
import pytest

from src.features import DropBadColumns, DropCorrelated, TopK


def test_drop_bad_removes_mostly_missing_and_constant_columns():
    nan = np.nan
    X = pd.DataFrame({
        "good":               [1, 2, 3, 4],
        "half_missing":       [1, 2, nan, nan],     # exactly 50%, so it stays
        "mostly_missing":     [1, nan, nan, nan],
        "constant":           [5, 5, 5, 5],
        "constant_with_gaps": [5, nan, 5, 5],
    })
    assert DropBadColumns().fit(X).keep_.tolist() == ["good", "half_missing"]


def test_drop_bad_uses_columns_chosen_in_fit():
    train = pd.DataFrame({"a": [1, 2, 3], "b": [5, 5, 5]})
    new = pd.DataFrame({"a": [7, 7, 7], "b": [1, 2, 3]})
    assert DropBadColumns().fit(train).transform(new).columns.tolist() == ["a"]


def test_drop_correlated_keeps_the_first_of_each_matching_group():
    # temp_F is temp_C in other units, and fan_speed falls as temp_C rises
    X = pd.DataFrame({
        "temp_C":    [20, 22, 25, 27, 30],
        "temp_F":    [68, 71.6, 77, 80.6, 86],
        "pressure":  [101, 99, 102, 100, 98],
        "fan_speed": [1200, 1150, 1080, 1050, 980],
    })
    assert DropCorrelated(threshold=0.95).fit(X).keep_.tolist() == ["temp_C", "pressure"]
    assert DropCorrelated(threshold=0.4).fit(X).keep_.tolist() == ["temp_C"]


def make_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 5)), columns=["a", "b", "c", "d", "e"])
    y = (X["d"] > 0).astype(int)
    return X, y


def test_keeps_the_column_that_predicts_y():
    X, y = make_data()
    assert TopK(k=1).fit(X, y).keep_.tolist() == ["d"]


def test_transform_returns_k_columns_and_all_rows():
    X, y = make_data()
    out = TopK(k=3).fit(X, y).transform(X)
    assert out.shape == (200, 3)
    assert "d" in out.columns


def test_k_larger_than_column_count_keeps_everything():
    X, y = make_data()
    assert set(TopK(k=99).fit(X, y).keep_) == set(X.columns)


def test_transform_uses_columns_chosen_in_fit():
    X, y = make_data()
    top = TopK(k=2).fit(X, y)
    new = X.iloc[:10] * -1
    assert top.transform(new).columns.tolist() == top.keep_.tolist()


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_1_is_an_error(k):
    X, y = make_data()
    with pytest.raises(ValueError):
        TopK(k=k).fit(X, y)
