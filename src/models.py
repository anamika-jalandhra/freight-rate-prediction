"""Model candidates. Each one has fit(train) and predict(query) -> dollars.

The chosen model (`HybridModel`) has two stages, both on log(rate per mile):
1. A ridge regression for the parts that must extrapolate beyond the training
   dates: distance curve, equipment, weight, market index, linear time trend and
   quarter-end ramp. Trees cannot extrapolate a trend.
2. A small LightGBM on the ridge residuals for non-linear and regional effects.
   It sees no date feature, so it cannot memorise a calendar period.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

from src.data import SEED, TARGET
from src.features import (
    COORDINATES,
    FeatureSet,
    build_features,
    quarter_end_ramp,
    static_features,
    trend,
)

LGB_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=SEED,
    deterministic=True,
    force_row_wise=True,
    verbose=-1,
)


class BandMedianBaseline:
    """Median rate per mile by equipment and distance band."""

    def fit(self, train: pd.DataFrame) -> "BandMedianBaseline":
        edges = np.unique(np.quantile(train["distance"], np.linspace(0, 1, 21)))
        self.edges = edges[1:-1]
        rpm = train[TARGET] / train["distance"]
        self.table = rpm.groupby([train["equipment"], self._band(train)]).median()
        return self

    def _band(self, df: pd.DataFrame) -> np.ndarray:
        return np.digitize(df["distance"], self.edges)

    def predict(self, query: pd.DataFrame) -> np.ndarray:
        index = pd.MultiIndex.from_arrays([query["equipment"], self._band(query)])
        return self.table.reindex(index).to_numpy() * query["distance"].to_numpy()


@dataclass
class LightGBMModel:
    """A single LightGBM, used to compare target transforms and feature groups."""

    target: str = "log_rpm"  # rate | log_rate | rpm | log_rpm
    features: FeatureSet = FeatureSet()

    def fit(self, train: pd.DataFrame) -> "LightGBMModel":
        self.history = train
        x = build_features(train, train)[self.features.columns]
        y = train[TARGET] / (train["distance"] if "rpm" in self.target else 1.0)
        self.model = lgb.LGBMRegressor(**LGB_PARAMS)
        self.model.fit(x, np.log(y) if self.target.startswith("log") else y)
        return self

    def predict(self, query: pd.DataFrame) -> np.ndarray:
        pred = self.model.predict(build_features(self.history, query)[self.features.columns])
        if self.target.startswith("log"):
            pred = np.exp(pred)
        return pred * (query["distance"].to_numpy() if "rpm" in self.target else 1.0)


@dataclass
class HybridModel:
    """Ridge for structure and extrapolation, plus LightGBM on its residuals."""

    use_trend: bool = True
    use_ramp: bool = True
    use_gbm: bool = True
    target: str = "log_rpm"  # log_rpm | rpm
    ridge_alpha: float = 1.0

    def _design(self, df: pd.DataFrame) -> np.ndarray:
        weight = df["weight"].fillna(self.weight_fill)
        parts = [
            self.distance_spline.transform(np.log(df[["distance"]].to_numpy())),
            self.weight_spline.transform(weight.to_numpy()[:, None]),
            df["weight"].isna(),
            df["equipment"].eq("Flatbed"),
            df["equipment"].eq("Reefer"),
            df["market_index"],
            (df[COORDINATES].to_numpy() - self.coord_mean) / self.coord_std,
        ]
        if self.use_trend:
            parts.append(trend(df["date"]))
        if self.use_ramp:
            ramp = quarter_end_ramp(df["date"])
            parts += [ramp, ramp**2]
        return np.column_stack([np.asarray(p, dtype=float) for p in parts])

    def fit(self, train: pd.DataFrame) -> "HybridModel":
        self.weight_fill = train["weight"].median()
        self.coord_mean = train[COORDINATES].mean().to_numpy()
        self.coord_std = train[COORDINATES].std().to_numpy()
        self.distance_spline = SplineTransformer(n_knots=8, include_bias=False).fit(
            np.log(train[["distance"]].to_numpy())
        )
        self.weight_spline = SplineTransformer(n_knots=6, include_bias=False).fit(
            train["weight"].dropna().to_numpy()[:, None]
        )
        rpm = train[TARGET] / train["distance"]
        y = np.log(rpm) if self.target == "log_rpm" else rpm
        x = self._design(train)
        self.ridge = Ridge(alpha=self.ridge_alpha).fit(x, y)
        if self.use_gbm:
            self.gbm = lgb.LGBMRegressor(**LGB_PARAMS)
            self.gbm.fit(static_features(train), y - self.ridge.predict(x))
        return self

    def predict(self, query: pd.DataFrame) -> np.ndarray:
        pred = self.ridge.predict(self._design(query))
        if self.use_gbm:
            pred = pred + self.gbm.predict(static_features(query))
        if self.target == "log_rpm":
            pred = np.exp(pred)
        return pred * query["distance"].to_numpy()
