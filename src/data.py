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
    # TODO 1: read secom.data into X
    # TODO 2: read secom_labels.data
    # TODO 3: build y from the label column
    # TODO 4: build t from the timestamp column
    raise NotImplementedError
