"""Checks for TopK on made-up data where only one column predicts y."""
import numpy as np
import pandas as pd

from src.features import TopK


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
