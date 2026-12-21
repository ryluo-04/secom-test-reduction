import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression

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

class TopK(BaseEstimator, TransformerMixin):
    """Keep the k columns with the largest |coefficient| in an L1 logistic regression.

    Put this after a scaler that outputs pandas: coefficients are only
    comparable when the columns share a scale, and keep_ needs column names.
    """
    def __init__(self, k=20):
        self.k = k

    def fit(self, X, y):
        if self.k < 1:
            raise ValueError(f"k must be at least 1, got {self.k}")
        # l1_ratio=1 is the L1 penalty; scikit-learn 1.10 removed penalty="l1"
        l1 = LogisticRegression(l1_ratio=1, solver="liblinear",
                                class_weight="balanced", max_iter=5000,
                                random_state=0)
        l1.fit(X, y)
        size = pd.Series(np.abs(l1.coef_[0]), index=X.columns)
        # stable sort: columns tied at zero stay in their original order
        self.ranking_ = size.sort_values(ascending=False, kind="stable")
        self.keep_ = self.ranking_.index[:self.k]
        return self

    def transform(self, X):
        return X[self.keep_]
