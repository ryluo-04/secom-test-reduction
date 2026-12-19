"""Load the UCI SECOM dataset."""
from pathlib import Path

import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def load_secom(data_dir=DEFAULT_DATA_DIR):
    """Return X, y, t from secom.data and secom_labels.data in data_dir.

    X: DataFrame, one row per run, one column per measurement. NaNs kept.
    y: Series of int, 0 = pass, 1 = fail (the file uses -1 = pass, 1 = fail).
    t: Series of datetime, one timestamp per run.
    """
    data_dir = Path(data_dir)
    X = pd.read_csv(data_dir / "secom.data", sep=r"\s+", header=None)
    labels = pd.read_csv(data_dir / "secom_labels.data", sep=r"\s+", header=None)
    y = (labels[0] == 1).astype(int)
    t = pd.to_datetime(labels[1], dayfirst=True)
    return X, y, t
