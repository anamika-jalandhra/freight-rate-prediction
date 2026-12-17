"""Feature engineering with no lookahead.

Every historical statistic for a row dated D uses only training rows dated
strictly before D. Training rows see an expanding history. Rows after the
training window (the Sep-Oct CV holdout, or Nov-Dec validation) see the whole
training history, as they will in production.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.data import TARGET

COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
# Rates climb over roughly the last 30 days of each quarter, then reset.
RAMP_DAYS = 30
TREND_ORIGIN = pd.Timestamp("2025-01-01")
EQUIPMENT_TYPES = ["Dry Van", "Flatbed", "Reefer"]

# Shrinks sparse lane/city averages toward the global history mean.
SMOOTHING = 10.0
# Window for the recent, market-wide rate level.
MARKET_WINDOW_DAYS = 28
ENCODING_KEYS: dict[str, list[str]] = {
    "lane": ["pickup", "delivery"],
    "lane_eq": ["pickup", "delivery", "equipment"],
    "pickup": ["pickup"],
    "delivery": ["delivery"],
}
BASE_FEATURES = [
    "distance",
    "log_distance",
    "weight",
    "market_index",
    "equipment",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "day_of_week",
]
HOLIDAY_FEATURES = ["days_to_holiday"]
QUOTE_FEATURES = ["quote_signal"]
HISTORY_FEATURES = [f"{name}_{stat}" for name in ENCODING_KEYS for stat in ("enc", "count")] + [
    "market_recent_logrpm"
]


@dataclass(frozen=True)
class FeatureSet:
    """Selects the feature groups; used for ablations in train.py."""

    history: bool = True
    holidays: bool = False
    quote_signal: bool = False
    columns: list[str] = field(init=False)

    def __post_init__(self) -> None:
        cols = list(BASE_FEATURES)
        if self.history:
            cols += HISTORY_FEATURES
        if self.holidays:
            cols += HOLIDAY_FEATURES
        if self.quote_signal:
            cols += QUOTE_FEATURES
        object.__setattr__(self, "columns", cols)


def trend(dates: pd.Series) -> np.ndarray:
    """Time since the start of 2025, in units of 100 days."""
    return (dates - TREND_ORIGIN).dt.days.to_numpy() / 100.0


def quarter_end_ramp(dates: pd.Series) -> np.ndarray:
    """0 until 30 days before quarter end, then linear up to 1 on the last day."""
    quarter_end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    days_left = (quarter_end - dates).dt.days.to_numpy()
    return np.clip(RAMP_DAYS - days_left, 0, None) / RAMP_DAYS


def static_features(df: pd.DataFrame) -> pd.DataFrame:
    """Load attributes only: no date, no label history, no quote_signal."""
    out = df[["distance", "weight", "market_index", *COORDINATES]].copy()
    out["equipment"] = df["equipment"].astype(pd.CategoricalDtype(EQUIPMENT_TYPES))
    return out


def log_rpm(df: pd.DataFrame) -> pd.Series:
    return np.log(df[TARGET] / df["distance"])


def _daily_history(history: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Cumulative sum/count of log rate-per-mile per key, by end of each date."""
    daily = (
        history.assign(_y=log_rpm(history))
        .groupby(keys + ["date"], observed=True)["_y"]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values("date")
    )
    daily[["cum_sum", "cum_count"]] = daily.groupby(keys, observed=True)[["sum", "count"]].cumsum()
    return daily[keys + ["date", "cum_sum", "cum_count"]]


def _asof(query: pd.DataFrame, table: pd.DataFrame, keys: list[str] | None) -> pd.DataFrame:
    """For each query row, the latest table row dated strictly before it."""
    q = query[["date"] + (keys or [])].reset_index().sort_values("date")
    merged = pd.merge_asof(
        q, table.sort_values("date"), on="date", by=keys, allow_exact_matches=False
    )
    return merged.set_index("index").reindex(query.index)


def _global_prior(history: pd.DataFrame, query: pd.DataFrame) -> pd.Series:
    """Expanding market-wide mean of log rate-per-mile before each query date."""
    daily = _daily_history(history.assign(_all=0), ["_all"]).drop(columns="_all")
    prior = _asof(query, daily, None)
    return prior["cum_sum"] / prior["cum_count"]


def _market_recent(history: pd.DataFrame, query: pd.DataFrame) -> pd.Series:
    """Mean log rate-per-mile over the last MARKET_WINDOW_DAYS of available history."""
    daily = history.assign(_y=log_rpm(history)).groupby("date")["_y"].agg(["sum", "count"])
    rolled = daily.rolling(f"{MARKET_WINDOW_DAYS}D").sum()
    table = (rolled["sum"] / rolled["count"]).rename("market_recent_logrpm").reset_index()
    return _asof(query, table, None)["market_recent_logrpm"]


def _holiday_distance(dates: pd.Series) -> pd.Series:
    """Signed days to the nearest US federal holiday, clipped to +/-7."""
    holidays = USFederalHolidayCalendar().holidays("2024-12-01", "2026-02-01").values
    diffs = (dates.values[:, None] - holidays[None, :]).astype("timedelta64[D]").astype(int)
    nearest = diffs[np.arange(len(dates)), np.abs(diffs).argmin(axis=1)]
    return pd.Series(np.clip(nearest, -7, 7), index=dates.index)


def build_features(history: pd.DataFrame, query: pd.DataFrame) -> pd.DataFrame:
    """Build every candidate feature for `query` using only labelled `history`.

    `history` may be `query` itself (training rows): the strict as-of join
    keeps each row's own date, and all later dates, out of its statistics.
    """
    out = query.copy()
    out["log_distance"] = np.log(out["distance"])
    out["day_of_week"] = out["date"].dt.dayofweek
    out["days_to_holiday"] = _holiday_distance(out["date"])
    out["equipment"] = out["equipment"].astype(pd.CategoricalDtype(EQUIPMENT_TYPES))
    history = history.assign(equipment=history["equipment"].astype(str))
    query_keys = out.assign(equipment=out["equipment"].astype(str))

    prior_mean = _global_prior(history, query_keys)
    for name, keys in ENCODING_KEYS.items():
        prior = _asof(query_keys, _daily_history(history, keys), keys)
        count = prior["cum_count"].fillna(0)
        total = prior["cum_sum"].fillna(0)
        out[f"{name}_count"] = count
        out[f"{name}_enc"] = (total + SMOOTHING * prior_mean) / (count + SMOOTHING)
    out["market_recent_logrpm"] = _market_recent(history, query_keys)
    return out
