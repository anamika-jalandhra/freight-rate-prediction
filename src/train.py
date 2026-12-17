"""Fit the final model and write every prediction file.

Run: python -m src.train
Writes data/validation_predictions_template.csv, validation_predictions.csv and
the predicted_rate column of data/december_chart_inputs.csv.

December handling: the chart file has no lat/lon, market_index or quote_signal.
lat/lon come from training (modal value per city), market_index from the
per-date median in validation.csv (a market-wide daily value; features only).
quote_signal is not used by the model (see NOTES.md), so nothing is imputed for it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cross_validate import CANDIDATES, FINAL_MODEL
from src.data import (
    DECEMBER_PATH,
    PREDICTIONS_PATH,
    TEMPLATE_PATH,
    build_template,
    clean_features,
    clean_train,
    december_features,
    load_december,
    load_train,
    load_validation,
)


def main() -> None:
    raw_train, validation = load_train(), load_validation()
    train, report = clean_train(raw_train)
    print("cleaning:", report)

    template = build_template(validation)
    template.to_csv(TEMPLATE_PATH, index=False)

    model = CANDIDATES[FINAL_MODEL]().fit(train)

    pred = model.predict(clean_features(validation))
    assert np.isfinite(pred).all() and (pred > 0).all()
    out = pd.DataFrame({"load_id": validation["load_id"], "predicted_rate": np.round(pred, 2)})
    assert out["load_id"].tolist() == template["load_id"].tolist()
    out.to_csv(PREDICTIONS_PATH, index=False)
    print(f"wrote {PREDICTIONS_PATH.name}: {len(out)} rows, median ${out.predicted_rate.median():,.0f}")

    dec = december_features(train, validation)
    dec_pred = model.predict(dec)
    assert np.isfinite(dec_pred).all() and (dec_pred > 0).all()
    final = load_december()
    final["predicted_rate"] = np.round(dec_pred, 2)
    final["date"] = final["date"].dt.strftime("%Y-%m-%d")
    final.to_csv(DECEMBER_PATH, index=False)
    print(final[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
