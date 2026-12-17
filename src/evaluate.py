"""Metrics and the time-based validation scheme.

Validation (Nov-Dec) comes after all of the training data (Jan-Oct), so every
fold trains on the past and scores the following two months.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimeFold:
    name: str
    train_end: str  # exclusive
    valid_end: str  # exclusive; the valid window starts at train_end


# Primary holdout, per the brief: train Jan-Aug, validate Sep-Oct.
HOLDOUT = TimeFold("holdout_sep_oct", "2025-09-01", "2025-11-01")
# Expanding windows with the same 2-month horizon, to check stability.
EXPANDING = [
    TimeFold("exp_may_jun", "2025-05-01", "2025-07-01"),
    TimeFold("exp_jul_aug", "2025-07-01", "2025-09-01"),
    HOLDOUT,
]


def split(df: pd.DataFrame, fold: TimeFold) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["date"] < fold.train_end]
    valid = df[(df["date"] >= fold.train_end) & (df["date"] < fold.valid_end)]
    return train, valid


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE ($, primary), RMSE ($) and MAPE (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err) / y_true) * 100),
    }
