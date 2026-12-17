# Working notes: Spotter freight rate prediction

## Task
Predict `posted_rate` (US$ per whole load) for 12,000 loads in `data/validation.csv` (1 Nov - 31 Dec 2025) from
48,000 labelled loads (1 Jan - 31 Oct 2025). `score.py` only validates file formats and draws the December chart; the real
metric is hidden, so MAE ($) is the main metric, with RMSE and MAPE.
Decisions agreed with the owner: MAE main metric; holdout train Jan-Aug / validate Sep-Oct plus expanding-window CV;
template rebuilt from `validation.csv` (IDs asserted to be exactly TE-000001..TE-012000); files copied to `data/`;
`score.py` and `requirements.txt` at the repo root; LightGBM (it installed fine, so no sklearn fallback needed).

## Findings (EDA)
* Rate per mile falls smoothly with distance ($2.77 at 180 mi to $1.87 at 2,800 mi); Flatbed is about +8% and
  Reefer about +12% over Dry Van.
* `market_index` is a market-wide daily value (within-day std 0.025, between-day 0.17), with a weekly cycle
  (Thursday high, Sunday low). It explains much of the day-to-day rate movement (coefficient about 0.14 on log rate per mile).
* Rates rise over roughly the last 30 days of each quarter and reset at the quarter start (about +3% on the last day
  of Q1/Q2, about +5% in raw weekly means). This is why trees alone fail on the Sep-Oct fold.
* Slow upward time trend (about +2% per 100 days) after controlling for market_index.
* Weight has a non-linear effect on rate (about +/-1%); city-level regional effects are around +/-3%
  (Texas/Gulf higher, north-east lower). No holiday effect (checked around 1 Jan, 26 May, 4 Jul, 1 Sep, 13 Oct).
* Residual noise of the structural model is about 2% (log scale) on clean rows, so MAPE on clean rows is about 1.6%.

## quote_signal: not used
* Jan-Mar, Jun, Sep: `quote_signal` is about equal to rate per mile (corr 0.99).
* Apr, May, Jul, Oct: it is about (constant - rate per mile) (corr -0.99). Aug: unrelated (corr -0.02).
* A model trained on it learns whichever regime dominates; the sign flips between months. In Nov-Dec its correlation
  with the model's predicted rate is 0.00, so it cannot help the test period (and the December file does not have it).
* CV: LightGBM + quote_signal scored MAE $121.8 vs $130.1 without it, but both are far behind the chosen model ($92.9).
  Using it gives no stable signal, so it is excluded and nothing is imputed for it in December.

## Data quality decisions
| Issue | Evidence | Decision |
|---|---|---|
| Corrupt labels | 677 train rows (1.4%; 340 high, 337 low): rate per mile <= 0.5x or >= 2x the median for equipment x distance band. Rate is 1.2-1.6% in every month, weekday, equipment type and city (city spread matches binomial noise); the multiplier is random (high 2.1-5.3x, low 0.17-0.47x) and independent of distance, so it is not a per-mile vs per-load mix-up or a constant factor like 10x. | Not repairable: dropped from training only, kept in every validation score |
| Negative weight | 292 train / 145 validation rows; residuals the same after abs() | abs() |
| Missing weight | 300 / 165; no rate bias | train median + missing flag |
| Missing market_index | 374 / 249; market-wide daily value | per-date median within the same file |
| Coordinates | One lat/lon per city (72 cities), but implausible for several (Baltimore lon -72.7, Los Angeles lat 28.6, Boston/Providence lon -69.5, Laredo lat 25.5) | Not corrected: constant per city, no ground truth; used as regional codes only |
| Duplicates | none by load_id or by full row | none |
| Distance | 70.0 is a floor (48 train / 21 validation rows); genuine short lanes | kept |
| Unseen cities | 8 cities appear only in validation (12% of rows) | lane/city history features not used; cold-start CV: MAE $41.9 hidden vs $38.7 seen |

## Validation design
Time-only splits (no random folds). Folds: train to Apr / valid May-Jun; train to Jun / valid Jul-Aug;
train to Aug / valid Sep-Oct (primary). Each fold cleans its own training window. Scores are on all validation rows
(including corrupt labels, which are irreducible noise) and on genuine rows (`mae_clean`).

## Results (mean of 3 folds; full table in `outputs/cv_summary.csv`)
Headline is MAE on all rows (the hidden test set may contain the same corrupt labels); "MAE clean" is secondary.

**Trend check:** mean predicted rate per mile is Sep 2.20 (actual clean 2.20), Oct 2.19 (2.21) from CV, then Nov 2.19 and Dec 2.25 from the final model. The trend term adds only +1.2 log-points over the 61 days after training ends; the December rise is the quarter-end ramp.

| Model | MAE $ | MAE clean $ | Sep-Oct MAE $ |
|---|---|---|---|
| Hybrid ridge + LightGBM, log rate per mile (chosen) | 92.9 | 38.9 | 93.7 |
| Hybrid, plain rate per mile | 95.3 | 41.4 | 95.2 |
| Ridge only | 100.4 | 46.5 | 100.6 |
| LightGBM only (any target) | about 130 | about 77 | about 170 |
| Median-per-band baseline | 155.9 | 102.6 | 132.9 |

Target choice: log(rate per mile) beat rate per mile slightly; for LightGBM alone, rate, log rate, rate per mile and
log rate per mile were within 1% of each other. Tree-only models fail because they cannot extrapolate the time trend and
quarter-end ramp. Lane-history features helped Sep-Oct but hurt the other folds (the "history" encodings carry the old
level forward), so they are not in the final model.

## December chart
* Fixed lane: Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb.
* lat/lon from the training mode per city (each city has one value). `market_index` = per-date median of `validation.csv`
  (features only, no labels), because it is a market-wide daily value. `quote_signal` is not needed.
* Output: $827 (1 Dec) rising to $888 (31 Dec); weekly cycle about +/-1% (Thu high, Sun low); no holiday effect, because none
  exists in the training data. Historical Lexington to Fort Wayne Dry Van: $758-$935, $2.1-$2.5/mile; December is
  $2.30-$2.47/mile. Smooth, neither flat nor erratic.

## Limits
* The hidden metric may differ from MAE. The corrupt-label rate in the test set (if any) is irreducible.
* The time trend and quarter-end ramp are extrapolated from Jan-Oct (two full quarter ends). If December differs, the
  error would be mostly a level shift of a few percent.

## Still to do by the owner
* Push to GitHub (git init was done; no remote), record the 2-3 minute Loom, and submit `report.docx`.
