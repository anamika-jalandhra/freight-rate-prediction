"""Data loading, cleaning and project paths.

Cleaning decisions (evidence in NOTES.md, "Phase 2 — EDA"):
* Negative weights are sign errors: we take the absolute value.
* Missing weight stays NaN; LightGBM handles missing values natively.
* Missing market_index is a market-wide daily value, so we fill it with the
  median of the same file's rows on the same date. This uses features only.
* Corrupted labels in training (a rate per mile <= 0.5x or >= 2x the typical
  rate for the row's equipment and distance) are dropped. They make up ~1.4%
  of rows and form clean, separate clusters.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "model"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"

SEED = 42
TARGET = "posted_rate"
EXPECTED_IDS = [f"TE-{i:06d}" for i in range(1, 12_001)]

# Thresholds on the ratio rate-per-mile / reference; the gap between them is empty.
OUTLIER_LOW, OUTLIER_HIGH = 0.5, 2.0


def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_PATH, parse_dates=["date"])


def load_validation() -> pd.DataFrame:
    return pd.read_csv(VALIDATION_PATH, parse_dates=["date"])


def load_december() -> pd.DataFrame:
    """The 31 fixed December rows, as provided, with every original column kept."""
    return pd.read_csv(DECEMBER_PATH, parse_dates=["date"])


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature-only cleaning, applied in the same way to train and validation."""
    out = df.copy()
    out["weight"] = out["weight"].abs()
    daily_median = out.groupby("date")["market_index"].transform("median")
    out["market_index"] = out["market_index"].fillna(daily_median)
    return out


def label_outlier_mask(df: pd.DataFrame) -> pd.Series:
    """True for rows whose label looks corrupted.

    The reference is the median rate per mile for the row's equipment type and
    distance band (20 quantile bands). Genuine loads stay within about 0.8-1.3x
    of it.
    """
    rpm = df[TARGET] / df["distance"]
    band = pd.qcut(df["distance"], 20, labels=False, duplicates="drop")
    reference = rpm.groupby([df["equipment"], band]).transform("median")
    ratio = rpm / reference
    return (ratio <= OUTLIER_LOW) | (ratio >= OUTLIER_HIGH)


def clean_train(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the cleaned training frame and counts of each fix, for the write-up."""
    report = {
        "rows_in": len(df),
        "negative_weight": int((df["weight"] < 0).sum()),
        "missing_weight": int(df["weight"].isna().sum()),
        "missing_market_index": int(df["market_index"].isna().sum()),
    }
    out = clean_features(df)
    outliers = label_outlier_mask(out)
    report["label_outliers_dropped"] = int(outliers.sum())
    out = out.loc[~outliers].reset_index(drop=True)
    report["rows_out"] = len(out)
    return out, report


def build_template(validation: pd.DataFrame) -> pd.DataFrame:
    """Recreate the missing template: validation load_ids in file order, empty rate."""
    ids = validation["load_id"].astype(str).tolist()
    assert ids == EXPECTED_IDS, "validation load_ids are not exactly TE-000001..TE-012000 in order"
    return pd.DataFrame({"load_id": ids, "predicted_rate": np.nan})


def december_features(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Complete the December chart rows with the features the model needs.

    * lat/lon: each city has exactly one coordinate pair in the data; we take the
      most common (the only) value from training.
    * market_index: market-wide daily value, so we use the per-date median of
      validation.csv rows (features only, no labels).
    """
    dec = load_december()
    coords = pd.concat(
        [
            train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
            train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        ]
    )
    modal = coords.groupby("city")[["lat", "lon"]].agg(lambda s: s.mode().iloc[0])
    for side in ("pickup", "delivery"):
        dec[f"{side}_lat"] = dec[side].map(modal["lat"])
        dec[f"{side}_lon"] = dec[side].map(modal["lon"])
    daily_index = clean_features(validation).groupby("date")["market_index"].median()
    dec["market_index"] = dec["date"].map(daily_index)
    assert dec[["pickup_lat", "delivery_lat", "market_index"]].notna().all().all()
    return dec
