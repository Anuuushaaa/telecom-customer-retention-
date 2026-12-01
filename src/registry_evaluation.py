"""Explicit evaluation metrics for MLflow registry candidates."""

import numpy as np

from sklearn.metrics import brier_score_loss

from src.optimization_evaluation import calculate_metrics


def calculate_registry_metrics(
    predictions,
    model_name,
    calibration_method,
    threshold=0.50,
):
    """Evaluate raw and calibrated validation probabilities."""

    required_columns = {
        "actual_churn",
        f"{model_name}_uncalibrated_probability",
        f"{model_name}_{calibration_method}_probability",
    }

    missing = required_columns - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    labels = predictions["actual_churn"].to_numpy()

    raw_probabilities = predictions[
        f"{model_name}_uncalibrated_probability"
    ].to_numpy(dtype=float)

    calibrated_probabilities = predictions[
        f"{model_name}_{calibration_method}_probability"
    ].to_numpy(dtype=float)

    raw_metrics = calculate_metrics(
        labels,
        raw_probabilities,
        threshold=threshold,
    )

    calibrated_metrics = calculate_metrics(
        labels,
        calibrated_probabilities,
        threshold=threshold,
    )

    result = {}

    for prefix, metrics in (
        ("uncalibrated", raw_metrics),
        ("calibrated", calibrated_metrics),
    ):
        for name, value in metrics.items():
            result[f"{prefix}_validation_{name}"] = float(value)

    result["uncalibrated_validation_brier_score"] = float(
        brier_score_loss(labels, raw_probabilities)
    )

    result["calibrated_validation_brier_score"] = float(
        brier_score_loss(labels, calibrated_probabilities)
    )

    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("Non-finite evaluation metrics.")

    return result


def main():
    """Display verified validation metrics without retraining."""

    import pandas as pd

    from src.threshold_tuning import load_calibrated_predictions
    from src.mlflow_packaging import (
        load_selected_calibration_methods,
    )

    predictions, metadata = load_calibrated_predictions()
    methods = load_selected_calibration_methods()

    records = []

    for model_name, method in methods.items():
        records.append({
            "model": model_name,
            "calibration_method": method,
            "classification_threshold": 0.50,
            **calculate_registry_metrics(
                predictions,
                model_name,
                method,
                threshold=0.50,
            ),
        })

    summary = pd.DataFrame(records)

    print("\nREGISTRY VALIDATION METRICS")
    print(f"Validation rows: {len(predictions):,}")

    print(
        summary.round(6).to_string(index=False)
    )

    print("\nNo models retrained.")
    print("No registry versions modified.")
    print("No test partition evaluated.")


if __name__ == "__main__":
    main()