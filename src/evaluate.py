import numpy as np

def escape_rate(y_true, y_pred):
    """
    fraction of fails classified as pass
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    escapes = ((y_true == 1) & (y_pred == 0)).sum()
    total = (y_true == 1).sum()
    return escapes / total

def overkill_rate(y_true, y_pred):
    """
    fraction of passes classified as fail
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    overkills = ((y_true == 0) & (y_pred == 1)).sum()
    total = (y_true == 0).sum()
    return overkills / total
