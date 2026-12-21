import numpy as np

def check_binary(*arrays):
    """Raise ValueError if any array holds something other than 0 (pass) and 1 (fail)."""
    for a in arrays:
        if not np.isin(a, [0, 1]).all():
            raise ValueError("expected only 0 (pass) and 1 (fail)")

def escape_rate(y_true, y_pred):
    """
    Fraction of fails (1) that were called a pass (0).
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    check_binary(y_true, y_pred)
    escapes = ((y_true == 1) & (y_pred == 0)).sum()
    total = (y_true == 1).sum()
    if total == 0:
        raise ValueError("escape rate needs at least one fail in y_true")
    return escapes / total

def overkill_rate(y_true, y_pred):
    """
    Fraction of passes (0) that were called a fail (1).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    check_binary(y_true, y_pred)
    overkills = ((y_true == 0) & (y_pred == 1)).sum()
    total = (y_true == 0).sum()
    if total == 0:
        raise ValueError("overkill rate needs at least one pass in y_true")
    return overkills / total
