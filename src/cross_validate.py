"""Compare model candidates on the time-based folds.

Run: python -m src.cross_validate
Writes outputs/cv_results.csv, outputs/cv_summary.csv and outputs/cold_start.csv.

Each fold cleans its own training window, so no later label affects it.
MAE is reported on all validation rows ("mae") and on the rows whose labels
look genuine ("mae_clean").
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.data import OUTPUT_DIR, SEED, TARGET, clean_features, clean_train, label_outlier_mask, load_train
from src.evaluate import EXPANDING, metrics, split
from src.features import FeatureSet
from src.models import BandMedianBaseline, HybridModel, LightGBMModel

N_COLD_CITIES = 8  # validation.csv contains 8 cities that never occur in training
COLD_REPEATS = 3

NO_HISTORY = FeatureSet(history=False)
CANDIDATES: dict[str, Callable] = {
    "baseline_band_median": BandMedianBaseline,
    "lgbm_rate": lambda: LightGBMModel("rate", NO_HISTORY),
    "lgbm_log_rate": lambda: LightGBMModel("log_rate", NO_HISTORY),
    "lgbm_rpm": lambda: LightGBMModel("rpm", NO_HISTORY),
    "lgbm_log_rpm": lambda: LightGBMModel("log_rpm", NO_HISTORY),
    "lgbm_log_rpm_history": lambda: LightGBMModel("log_rpm", FeatureSet()),
    "lgbm_log_rpm_holidays": lambda: LightGBMModel("log_rpm", FeatureSet(history=False, holidays=True)),
    "lgbm_log_rpm_quote_signal": lambda: LightGBMModel(
        "log_rpm", FeatureSet(history=False, quote_signal=True)
    ),
    "ridge_only": lambda: HybridModel(use_gbm=False),
    "hybrid_no_trend": lambda: HybridModel(use_trend=False),
    "hybrid_no_ramp": lambda: HybridModel(use_ramp=False),
    "hybrid_rpm": lambda: HybridModel(target="rpm"),
    "hybrid": HybridModel,
}
FINAL_MODEL = "hybrid"


def run_folds(raw: pd.DataFrame, genuine: pd.Series) -> pd.DataFrame:
    rows = []
    for fold in EXPANDING:
        train_raw, valid_raw = split(raw, fold)
        train, _ = clean_train(train_raw)
        valid = clean_features(valid_raw)
        y, ok = valid[TARGET].to_numpy(), genuine.loc[valid.index].to_numpy()
        for name, make in CANDIDATES.items():
            pred = make().fit(train).predict(valid)
            clean = metrics(y[ok], pred[ok])
            rows.append(
                {
                    "model": name,
                    "fold": fold.name,
                    **metrics(y, pred),
                    **{f"{k}_clean": value for k, value in clean.items()},
                    "bias_pct_clean": float(np.mean(pred[ok] / y[ok] - 1) * 100),
                }
            )
    return pd.DataFrame(rows)


def run_cold_start(raw: pd.DataFrame, genuine: pd.Series) -> pd.DataFrame:
    """Hide 8 random cities from training, then score only loads touching them."""
    rng = np.random.default_rng(SEED)
    cities = np.array(sorted(set(raw["pickup"]) | set(raw["delivery"])))
    rows = []
    for fold in EXPANDING:
        train_raw, valid_raw = split(raw, fold)
        for repeat in range(COLD_REPEATS):
            hidden = rng.choice(cities, N_COLD_CITIES, replace=False)
            touches = lambda d: d["pickup"].isin(hidden) | d["delivery"].isin(hidden)  # noqa: E731
            train, _ = clean_train(train_raw[~touches(train_raw)])
            valid = clean_features(valid_raw)
            valid = valid[touches(valid) & genuine.loc[valid.index]]
            full, _ = clean_train(train_raw)
            for name in ("lgbm_log_rpm_history", FINAL_MODEL):
                for setting, data in (("cities_hidden", train), ("cities_seen", full)):
                    pred = CANDIDATES[name]().fit(data).predict(valid)
                    rows.append(
                        {"model": name, "fold": fold.name, "repeat": repeat, "setting": setting}
                        | metrics(valid[TARGET], pred)
                    )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    raw = load_train()
    genuine = ~label_outlier_mask(raw)  # used to report mae_clean, never to train

    results = run_folds(raw, genuine)
    results.to_csv(OUTPUT_DIR / "cv_results.csv", index=False, float_format="%.4f")
    by_fold = results.pivot(index="model", columns="fold", values="mae").add_prefix("mae_")
    means = results.groupby("model")[["mae", "rmse", "mape", "mae_clean", "mape_clean"]].mean()
    summary = means.join(by_fold).sort_values("mae")
    summary.to_csv(OUTPUT_DIR / "cv_summary.csv", float_format="%.4f")
    print(summary.round(2).to_string())

    cold = run_cold_start(raw, genuine)
    cold.to_csv(OUTPUT_DIR / "cold_start.csv", index=False, float_format="%.4f")
    print("\nCold-start check (genuine labels only)")
    print(cold.groupby(["model", "setting"])[["mae", "mape"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
