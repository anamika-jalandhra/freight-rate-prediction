# Freight rate prediction

Predicts `posted_rate` (US$ per load) for `data/validation.csv`. The assessment brief is in
`freight-rate-ml-assessment-1-.pdf`; the original task README is in `docs/ORIGINAL_README.md`.

## Run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m src.run_all
```

`src.run_all` runs, in order: time-based cross-validation (`src.cross_validate`), the final fit and all
predictions (`src.train`), the official scorer, and the report (`src.report`). It takes about 3 minutes.
To run only the official check, after training:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Outputs

| File | What |
|---|---|
| `validation_predictions.csv` | 12,000 predictions, columns `load_id,predicted_rate` |
| `data/december_chart_inputs.csv` | the 31 fixed December rows with `predicted_rate` filled |
| `data/validation_predictions_template.csv` | rebuilt from `validation.csv` (the template was not supplied) |
| `scorer_results/candidate_december.png` | December chart from `score.py` (git-ignored; regenerated) |
| `report.docx` | validation approach, CV table, data-quality log, December chart |
| `outputs/cv_*.csv`, `outputs/cold_start.csv` | CV results |

## Method in brief

* Split: by time only. Primary holdout is train Jan-Aug / validate Sep-Oct, plus expanding windows
  (train to Apr / validate May-Jun, train to Jun / validate Jul-Aug). Metric: MAE ($), with RMSE and MAPE.
* Target: log(rate per mile), then multiplied back by distance.
* Model: ridge regression (distance and weight curves, equipment, market_index, time trend, quarter-end ramp)
  plus a LightGBM on the ridge residuals. `quote_signal` is not used.
* No lookahead: the final model uses no label-history features. Candidates that do use them are computed strictly
  from earlier dates (`src/features.py`).
* Details, evidence and decisions: `NOTES.md` and `report.docx`.

## Layout

`src/data.py` loading and cleaning, `src/features.py` features, `src/models.py` models, `src/evaluate.py` folds and
metrics, `src/cross_validate.py`, `src/train.py`, `src/report.py`, `src/run_all.py`. `score.py` and `requirements.txt`
are the files provided with the assessment, unchanged.
