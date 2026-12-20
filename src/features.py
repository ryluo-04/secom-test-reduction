import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class DropCorrelated(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = X.corr().abs()
        mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
        upper = corr.where(mask)
        too_high = (upper > self.threshold).any()
        to_drop = upper.columns[too_high]
        self.keep_ = X.columns.drop(to_drop)
        return self
    
    def transform(self, X):
        return X[self.keep_]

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