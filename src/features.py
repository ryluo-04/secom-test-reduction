import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DropBadColumns(BaseEstimator, TransformerMixin):
    def __init__(self, max_missing=0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        too_missing = X.isna().mean() > self.max_missing
        constant = X.nunique() <= 1
        self.keep_ = X.columns[~(too_missing | constant)]
        return self

    def transform(self, X):
        return X[self.keep_]