"""Run the full pipeline: CV, final fit and predictions, scorer, report."""
from __future__ import annotations

import subprocess
import sys

from src import cross_validate, report, train
from src.data import ROOT


def main() -> None:
    cross_validate.main()
    train.main()
    subprocess.run(
        [sys.executable, "score.py", "--predictions", "validation_predictions.csv",
         "--december-predictions", "data/december_chart_inputs.csv"],
        cwd=ROOT, check=True,
    )
    report.main()


if __name__ == "__main__":
    main()
