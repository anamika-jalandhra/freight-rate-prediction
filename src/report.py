"""Build report.docx from the CV outputs and the scorer's December chart.

Run: python -m src.report   (after src.cross_validate, src.train and score.py)
"""
from __future__ import annotations

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

from src.data import OUTPUT_DIR, ROOT, clean_train, load_train

CHART = ROOT / "scorer_results" / "candidate_december.png"
LABELS = {
    "hybrid": "Ridge + LightGBM residual (chosen)",
    "hybrid_rpm": "Hybrid, target = rate/mile (not log)",
    "ridge_only": "Ridge only (no LightGBM)",
    "hybrid_no_ramp": "Hybrid without quarter-end ramp",
    "hybrid_no_trend": "Hybrid without time trend",
    "lgbm_log_rpm_quote_signal": "LightGBM + quote_signal",
    "lgbm_rpm": "LightGBM, target = rate/mile",
    "lgbm_log_rpm": "LightGBM, target = log(rate/mile)",
    "lgbm_rate": "LightGBM, target = rate",
    "lgbm_log_rate": "LightGBM, target = log(rate)",
    "lgbm_log_rpm_holidays": "LightGBM + holiday distance",
    "lgbm_log_rpm_history": "LightGBM + lane history stats",
    "baseline_band_median": "Baseline: median rate/mile by equipment and distance band",
}


def bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def table(doc: Document, header: list[str], rows: list[list[str]]) -> None:
    t = doc.add_table(rows=1, cols=len(header), style="Light Grid Accent 1")
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = text
    for row in rows:
        for cell, text in zip(t.add_row().cells, row):
            cell.text = text
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)


def main() -> None:
    summary = pd.read_csv(OUTPUT_DIR / "cv_summary.csv", index_col="model")
    cold = pd.read_csv(OUTPUT_DIR / "cold_start.csv").groupby(["model", "setting"])["mae"].mean()
    _, clean = clean_train(load_train())

    doc = Document()
    doc.styles["Normal"].font.size = Pt(10)
    doc.add_heading("Freight rate prediction: validation approach and results", 0)

    doc.add_heading("1. Task and metric", 1)
    doc.add_paragraph(
        "Predict posted_rate (US$ per load) for 12,000 loads dated 1 Nov - 31 Dec 2025, "
        "using 48,000 labelled loads dated 1 Jan - 31 Oct 2025. The official metric is hidden, so MAE in dollars is the "
        "main metric; RMSE and MAPE are reported too."
    )

    doc.add_heading("2. Split and validation", 1)
    bullets(doc, [
        "The final test period lies entirely after the training period, so every split is by time. No random folds: "
        "rates drift over time and a random split would leak neighbouring days.",
        "Primary holdout: train Jan-Aug, validate Sep-Oct (the two months nearest to the test period).",
        "Stability check: expanding windows with the same two-month horizon. Fold 1 trains Jan-Apr and validates "
        "May-Jun; fold 2 trains Jan-Jun and validates Jul-Aug; fold 3 is the primary holdout.",
        "Every fold cleans its own training window. Any statistic used for a row (lane averages, market level) comes "
        "only from earlier dates. The final model does not use label history at all (see section 5).",
        "Training-label outliers are removed from the training data, but validation scores keep every row. 'MAE' "
        "includes the corrupt labels, which no model can predict. 'MAE clean' excludes them.",
        "Cold-start check: 8 cities in the test file never appear in training (12% of rows). I hid 8 random cities "
        f"from each fold and scored loads touching them: the chosen model's MAE went from "
        f"${cold[('hybrid', 'cities_seen')]:.1f} to ${cold[('hybrid', 'cities_hidden')]:.1f}.",
    ])

    doc.add_heading("3. Results (time-based CV, mean of 3 folds)", 1)
    best = summary.loc["hybrid"]
    doc.add_paragraph(
        f"Headline: MAE ${best.mae:.1f} on all validation rows (RMSE ${best.rmse:.0f}, MAPE {best.mape:.2f}%). "
        f"On the Sep-Oct holdout alone it is ${best.mae_holdout_sep_oct:.1f}. "
        f"Secondary: MAE ${best.mae_clean:.1f} excluding rows with corrupt labels. The headline keeps every row because the "
        "hidden test labels may contain the same corruption, and no model can predict it (see section 4). "
        "The secondary figure shows how well the model fits genuine loads."
    )
    rows = []
    for name, r in summary.iterrows():
        rows.append([
            LABELS[name], f"{r.mae:.1f}", f"{r.rmse:.0f}", f"{r.mape:.2f}", f"{r.mae_clean:.1f}",
            f"{r.mae_exp_may_jun:.1f}", f"{r.mae_exp_jul_aug:.1f}", f"{r.mae_holdout_sep_oct:.1f}",
        ])
    table(doc, ["Model", "MAE $", "RMSE $", "MAPE %", "MAE $ clean", "May-Jun", "Jul-Aug", "Sep-Oct"], rows)
    doc.add_paragraph(
        "RMSE is dominated by the ~1.4% of rows with corrupt labels (rate 2-6x or 0.1-0.5x normal), so it is nearly "
        "identical for all models. The three right-hand columns are MAE per fold (all rows)."
    ).paragraph_format.space_before = Pt(6)
    bullets(doc, [
        "Target: log(rate per mile) beat modelling rate or log(rate) directly in this setup, and slightly beat "
        "plain rate per mile. Predicting per mile removes the distance scale, so the model only learns the "
        "price level and its adjustments.",
        "Model: a ridge regression handles the distance curve, equipment, weight, market_index, a linear time trend "
        "and a quarter-end ramp (rates rise over the last ~30 days of each quarter, then reset). A small LightGBM fits "
        "the ridge residuals on distance, weight, market_index, coordinates and equipment. Tree-only models cannot "
        "extrapolate the trend and ramp: they score $130 vs $93, and fail worst on the Sep-Oct fold.",
        "Dropping the trend or the ramp costs $24-26 MAE, so both are needed.",
    ])

    doc.add_heading("4. Data quality: issues and fixes", 1)
    table(doc, ["Issue", "Finding", "Decision"], [
        ["Corrupt labels", f"{clean['label_outliers_dropped']} training rows ({clean['label_outliers_dropped'] / clean['rows_in']:.1%}) with rate per mile "
         "<= 0.5x or >= 2x the median for their equipment and distance band (340 high, 337 low). They are spread evenly across "
         "months, weekdays, equipment, cities and distances. The multiplier is not constant (high 2.1-5.3x, low 0.17-0.47x) and does "
         "not depend on distance, so they are not a per-mile vs per-load mix-up or a fixed factor such as 10x.",
         "Cannot be repaired. Dropped from training only; kept in every validation score."],
        ["Negative weight", f"{clean['negative_weight']} train rows (and 145 in validation) with weight < 0; the absolute value fits the "
         "same relationship to rate as positive weights.", "Take the absolute value."],
        ["Missing weight", f"{clean['missing_weight']} train rows, 165 in validation. Missing rows show no rate bias.",
         "Impute the training median and add a missing flag."],
        ["Missing market_index", f"{clean['missing_market_index']} train rows, 249 in validation. market_index is a market-wide daily value "
         "(within-day std 0.025 vs between-day 0.17).", "Fill with the per-date median of the same file (features only)."],
        ["Coordinates", "Each city has one fixed lat/lon, but many are not real (Baltimore lon -72.7, Los Angeles lat 28.6, "
         "Boston and Providence lon -69.5).", "Not corrected: there is no ground truth, and per-city values are constant, so they act "
         "as consistent regional codes. Distance is taken from the distance column."],
        ["Duplicates", "No duplicate load_id or full-row duplicates in either file.", "None needed."],
        ["Distance floor", "Distance has a floor of exactly 70 miles (48 train rows). Those lanes are genuinely about 70-75 miles.", "Kept."],
        ["Extreme rates", "Rate per mile ranges $0.33-$14.1; the 0.5-2x band holds 98.6% of rows.", "See corrupt labels."],
        ["quote_signal", "In Jan-Mar, Jun and Sep it equals the rate per mile almost exactly (corr 0.99); in Apr, May, Jul and "
         "Oct it is the reverse (corr -0.99); in Aug it is unrelated. In Nov-Dec its correlation with the model's rate is 0.00.",
         "Not used. A model with it scored worse in CV, and it carries no signal for the test period."],
    ])

    doc.add_heading("5. December chart", 1)
    bullets(doc, [
        "The chart file holds one lane (Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb) for 31 dates, with no coordinates, "
        "market_index or quote_signal.",
        "Coordinates come from the most common value per city in training. market_index uses the per-date median from "
        "validation.csv (features only, no labels). quote_signal is not a model input, so nothing is imputed.",
        "The curve shows a weekly cycle from market_index (Thursday high, Sunday low) and the end-of-quarter climb to $888 on 31 Dec. "
        "Historical Lexington to Fort Wayne Dry Van loads in training were $758-$935 (about $2.1-$2.5 per mile). The December "
        "predictions are $827-$888 (about $2.3-$2.5 per mile).",
    ])
    doc.add_picture(str(CHART), width=Inches(6.3))

    doc.add_heading("6. Reproduce", 1)
    doc.add_paragraph("See README.md. Single command: python -m src.run_all")
    doc.save(ROOT / "report.docx")
    print("wrote report.docx")


if __name__ == "__main__":
    main()
