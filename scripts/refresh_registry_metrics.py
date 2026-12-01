"""Refresh registry evaluation reports without modifying MLflow."""

from pathlib import Path

import pandas as pd

from src.mlflow_promotion import enrich_validation_metrics
from src.threshold_tuning import load_calibrated_predictions


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports" / "mlflow"

REPORT_NAMES = (
    "registered_model_summary.csv",
    "model_promotion_summary.csv",
)


def main():

    predictions, _ = load_calibrated_predictions()

    updated_reports = {}

    # Validate both reports before writing either.
    for name in REPORT_NAMES:

        path = REPORTS_DIR / name

        original = pd.read_csv(path)

        updated = enrich_validation_metrics(
            original,
            predictions,
        )

        pd.testing.assert_frame_equal(
            original,
            updated[original.columns],
        )

        updated_reports[path] = updated

    # Preserve existing reports before replacement.
    for path in updated_reports:

        backup = path.with_suffix(".csv.bak")

        if not backup.exists():
            backup.write_bytes(path.read_bytes())

    for path, updated in updated_reports.items():

        temporary = path.with_suffix(".csv.tmp")

        updated.to_csv(temporary, index=False)

        temporary.replace(path)

        print(f"\nUpdated: {path.name}")

        print(
            updated[
                [
                    "model",
                    "classification_threshold",
                    "uncalibrated_validation_f1",
                    "calibrated_validation_f1",
                    "calibrated_validation_brier_score",
                ]
            ].to_string(index=False)
        )

    print("\nReport refresh successful.")
    print("Original report backups preserved.")
    print("Existing model versions unchanged.")
    print("Registry aliases unchanged.")
    print("Promotion history unchanged.")
    print("No model retraining performed.")


if __name__ == "__main__":
    main()