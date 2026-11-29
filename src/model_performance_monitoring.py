
"""
Model performance monitoring for Telecom Customer Retention.

Uses the full validation population as the performance
benchmark and compares selected customer populations
against that benchmark.

These are simulated population shifts, not independent
temporal production evaluations.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from evidently import (
    Report,
    Dataset,
    DataDefinition,
    BinaryClassification,
)

from evidently.presets import ClassificationPreset

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
)

from frontend.api_client import TelecomAPIClient

from src.monitoring_config import (
    PERFORMANCE_REPORTS_DIR,
    DEFAULT_MONITORING_CONFIG,
)

from src.monitoring_data import (
    MonitoringBatch,
    SUPPORTED_SCENARIOS,
    load_monitoring_partitions,
    select_monitoring_scenario,
    get_active_model_info,
    collect_monitoring_predictions,
)

from src.prediction_drift_monitoring import (
    validate_prediction_data,
    validate_model_consistency,
)

from src.data_quality_monitoring import (
    write_json_report,
)


PERFORMANCE_COLUMNS = (
    "Churn",
    "prediction",
    "churn_probability",
)

PERFORMANCE_METRICS = (
    "roc_auc",
    "average_precision",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "brier_score",
    "log_loss",
)

CONFUSION_MATRIX_FIELDS = (
    "true_negatives",
    "false_positives",
    "false_negatives",
    "true_positives",
)

EVIDENTLY_METRIC_MAPPING = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1Score": "f1",
    "RocAuc": "roc_auc",
    "LogLoss": "log_loss",
    "TPR": "recall",
    "TNR": "specificity",
    "FPR": "false_positive_rate",
    "FNR": "false_negative_rate",
}

STATUS_PRIORITY = {
    "NOT_AVAILABLE": -1,
    "PASS": 0,
    "WARNING": 1,
    "CRITICAL": 2,
}


# ============================================================
# PERFORMANCE CALCULATION
# ============================================================

def calculate_performance_metrics(
    dataframe,
    config=DEFAULT_MONITORING_CONFIG,
):

    data = validate_prediction_data(
        dataframe,
        config=config,
    )

    metrics = {
        "rows": len(data),
        "labels_available": "Churn" in data.columns,
        "both_classes_available": False,
        "positive_count": None,
        "negative_count": None,
        "actual_churn_rate": None,
        "predicted_churn_rate": float(
            data["prediction"].mean()
        ),
        "mean_churn_probability": float(
            data["churn_probability"].mean()
        ),
        "false_positive_rate": None,
        "false_negative_rate": None,
    }

    for metric in PERFORMANCE_METRICS:

        metrics[metric] = None

    for field in CONFUSION_MATRIX_FIELDS:

        metrics[field] = None

    if not metrics["labels_available"]:

        metrics["availability_status"] = (
            "NOT_AVAILABLE"
        )

        metrics["availability_reason"] = (
            "Actual churn labels are unavailable."
        )

        return metrics

    y_true = data["Churn"].astype(int)

    y_pred = data["prediction"].astype(int)

    y_prob = data["churn_probability"].astype(float)

    positive_count = int(y_true.sum())

    negative_count = len(y_true) - positive_count

    both_classes = (
        positive_count > 0
        and negative_count > 0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    metrics.update({
        "both_classes_available": both_classes,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "actual_churn_rate": float(y_true.mean()),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": (
            float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            )
            if tp + fp > 0
            else None
        ),
        "recall": (
            float(tp / (tp + fn))
            if tp + fn > 0
            else None
        ),
        "specificity": (
            float(tn / (tn + fp))
            if tn + fp > 0
            else None
        ),
        "f1": (
            float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            )
            if 2 * tp + fp + fn > 0
            else None
        ),
        "brier_score": float(
            brier_score_loss(y_true, y_prob)
        ),
        "log_loss": float(
            log_loss(
                y_true,
                y_prob,
                labels=[0, 1],
            )
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_positive_rate": (
            float(fp / (fp + tn))
            if fp + tn > 0
            else None
        ),
        "false_negative_rate": (
            float(fn / (fn + tp))
            if fn + tp > 0
            else None
        ),
    })

    if both_classes:

        metrics.update({
            "roc_auc": float(
                roc_auc_score(y_true, y_prob)
            ),
            "average_precision": float(
                average_precision_score(
                    y_true,
                    y_prob,
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),
            "availability_status": "AVAILABLE",
            "availability_reason": None,
        })

    else:

        metrics["availability_status"] = (
            "PARTIALLY_AVAILABLE"
        )

        metrics["availability_reason"] = (
            "Only one actual target class is present."
        )

    return metrics


# ============================================================
# PERFORMANCE ALERT CONFIGURATION
# ============================================================

def get_performance_alert_rules(
    config=DEFAULT_MONITORING_CONFIG,
):

    return {
        "roc_auc": {
            "direction": "higher_is_better",
            "warning": config.roc_auc_warning,
            "critical": config.roc_auc_critical,
        },
        "recall": {
            "direction": "higher_is_better",
            "warning": config.recall_warning,
            "critical": config.recall_critical,
        },
        "f1": {
            "direction": "higher_is_better",
            "warning": config.f1_warning,
            "critical": config.f1_critical,
        },
        "brier_score": {
            "direction": "lower_is_better",
            "warning": config.brier_warning,
            "critical": config.brier_critical,
        },
    }


def validate_performance_value(value):

    if value is None:

        return None

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(
            value,
            (int, float, np.integer, np.floating),
        )
        or not math.isfinite(value)
    ):

        raise ValueError(
            "Invalid performance metric value."
        )

    return float(value)


# ============================================================
# PERFORMANCE DEGRADATION
# ============================================================

def calculate_metric_degradation(
    baseline_value,
    current_value,
    direction,
):

    if direction not in (
        "higher_is_better",
        "lower_is_better",
    ):

        raise ValueError(
            f"Unsupported metric direction: {direction}"
        )

    baseline_value = validate_performance_value(
        baseline_value
    )

    current_value = validate_performance_value(
        current_value
    )

    if (
        baseline_value is None
        or current_value is None
    ):

        return None

    if direction == "higher_is_better":

        return baseline_value - current_value

    return current_value - baseline_value


def classify_performance_degradation(
    degradation,
    warning_threshold,
    critical_threshold,
):

    warning_threshold = validate_performance_value(
        warning_threshold
    )

    critical_threshold = validate_performance_value(
        critical_threshold
    )

    if (
        warning_threshold is None
        or critical_threshold is None
        or not 0 <= warning_threshold < critical_threshold <= 1
    ):

        raise ValueError(
            "Invalid performance alert thresholds."
        )

    degradation = validate_performance_value(
        degradation
    )

    if degradation is None:

        return "NOT_AVAILABLE"

    if (
        degradation >= critical_threshold
        or math.isclose(
            degradation,
            critical_threshold,
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):

        return "CRITICAL"

    if (
        degradation >= warning_threshold
        or math.isclose(
            degradation,
            warning_threshold,
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):

        return "WARNING"

    return "PASS"


def evaluate_performance_alerts(
    baseline_metrics,
    current_metrics,
    config=DEFAULT_MONITORING_CONFIG,
):

    rules = get_performance_alert_rules(
        config=config
    )

    alerts = []

    for metric, rule in rules.items():

        baseline_value = baseline_metrics[metric]

        current_value = current_metrics[metric]

        degradation = calculate_metric_degradation(
            baseline_value,
            current_value,
            rule["direction"],
        )

        status = classify_performance_degradation(
            degradation,
            rule["warning"],
            rule["critical"],
        )

        alerts.append({
            "metric": metric,
            "baseline_value": baseline_value,
            "current_value": current_value,
            "direction": rule["direction"],
            "degradation": degradation,
            "warning_threshold": rule["warning"],
            "critical_threshold": rule["critical"],
            "status": status,
        })

    return alerts


def get_overall_performance_status(alerts):

    if not alerts:

        return "NOT_AVAILABLE"

    statuses = [
        alert["status"]
        for alert in alerts
    ]

    if any(
        status not in STATUS_PRIORITY
        for status in statuses
    ):

        raise ValueError(
            "Unknown performance alert status."
        )

    if "CRITICAL" in statuses:

        return "CRITICAL"

    if "WARNING" in statuses:

        return "WARNING"

    if "NOT_AVAILABLE" in statuses:

        return "NOT_AVAILABLE"

    return "PASS"


# ============================================================
# METRIC COMPARISON
# ============================================================

def compare_performance_metrics(
    baseline_metrics,
    current_metrics,
):

    comparisons = []

    for metric in PERFORMANCE_METRICS:

        baseline_value = baseline_metrics[metric]

        current_value = current_metrics[metric]

        change = None

        if (
            baseline_value is not None
            and current_value is not None
        ):

            change = (
                current_value - baseline_value
            )

        comparisons.append({
            "metric": metric,
            "baseline_value": baseline_value,
            "current_value": current_value,
            "change": change,
        })

    return comparisons


# ============================================================
# EVIDENTLY CLASSIFICATION REPORT
# ============================================================

def generate_performance_report(
    baseline_data,
    current_data,
    config=DEFAULT_MONITORING_CONFIG,
):

    baseline = validate_prediction_data(
        baseline_data,
        config=config,
    )

    current = validate_prediction_data(
        current_data,
        config=config,
    )

    for name, data in (
        ("baseline", baseline),
        ("current", current),
    ):

        if "Churn" not in data.columns:

            raise ValueError(
                f"Missing {name} target labels."
            )

        if data["Churn"].nunique() != 2:

            raise ValueError(
                f"Both target classes required in {name} data."
            )

    definition = DataDefinition(
        numerical_columns=[
            "churn_probability"
        ],
        categorical_columns=[
            "Churn",
            "prediction",
        ],
        classification=[
            BinaryClassification(
                target="Churn",
                prediction_labels="prediction",
                prediction_probas="churn_probability",
                pos_label=1,
            )
        ],
    )

    baseline_dataset = Dataset.from_pandas(
        baseline[list(PERFORMANCE_COLUMNS)],
        data_definition=definition,
    )

    current_dataset = Dataset.from_pandas(
        current[list(PERFORMANCE_COLUMNS)],
        data_definition=definition,
    )

    report = Report([
        ClassificationPreset()
    ])

    result = report.run(
        current_data=current_dataset,
        reference_data=baseline_dataset,
    )

    return result


# ============================================================
# EVIDENTLY CROSS-VALIDATION
# ============================================================

def verify_evidently_metrics(
    report_output,
    expected_metrics,
    tolerance=1e-8,
):

    metrics = report_output.get("metrics")

    if not isinstance(metrics, list):

        raise ValueError(
            "Missing Evidently classification metrics."
        )

    verified = []

    seen_metrics = set()

    for metric in metrics:

        metric_config = metric.get(
            "config", {}
        )

        metric_type = metric_config.get(
            "type", ""
        )

        metric_name = metric_type.split(":")[-1]

        if metric_name not in EVIDENTLY_METRIC_MAPPING:

            continue

        if metric_name in seen_metrics:

            raise ValueError(
                f"Duplicate Evidently metric: {metric_name}"
            )

        seen_metrics.add(metric_name)

        sklearn_name = EVIDENTLY_METRIC_MAPPING[
            metric_name
        ]

        expected = expected_metrics[
            sklearn_name
        ]

        observed = validate_performance_value(
            metric.get("value")
        )

        if expected is None:

            verified.append({
                "evidently_metric": metric_name,
                "sklearn_metric": sklearn_name,
                "evidently_value": observed,
                "sklearn_value": None,
                "absolute_error": None,
                "verified": None,
            })

            continue

        if observed is None:

            raise ValueError(
                f"Missing Evidently value: {metric_name}"
            )

        absolute_error = abs(
            observed - expected
        )

        if absolute_error > tolerance:

            raise ValueError(
                "Evidently and scikit-learn disagree: "
                f"{metric_name}; "
                f"Evidently={observed}; "
                f"scikit-learn={expected}"
            )

        verified.append({
            "evidently_metric": metric_name,
            "sklearn_metric": sklearn_name,
            "evidently_value": observed,
            "sklearn_value": expected,
            "absolute_error": absolute_error,
            "verified": True,
        })

    missing_metrics = (
        set(EVIDENTLY_METRIC_MAPPING)
        - seen_metrics
    )

    if missing_metrics:

        raise ValueError(
            "Missing Evidently classification metrics: "
            f"{sorted(missing_metrics)}"
        )

    return verified


# ============================================================
# VALIDATION SUBSET PREDICTIONS
# ============================================================

def select_scenario_predictions(
    baseline_batch,
    scenario_raw,
    scenario,
):

    if scenario not in SUPPORTED_SCENARIOS:

        raise ValueError(
            f"Unsupported monitoring scenario: {scenario}"
        )

    if scenario_raw["customerID"].duplicated().any():

        raise ValueError(
            "Duplicate scenario customer IDs."
        )

    baseline = baseline_batch.data.set_index(
        "customerID",
        drop=False,
        verify_integrity=True,
    )

    customer_ids = scenario_raw[
        "customerID"
    ].tolist()

    missing_ids = (
        set(customer_ids)
        - set(baseline.index)
    )

    if missing_ids:

        raise ValueError(
            "Scenario customers are missing from "
            "baseline predictions."
        )

    selected = (
        baseline
        .loc[customer_ids]
        .reset_index(drop=True)
        .copy()
    )

    if selected["customerID"].tolist() != customer_ids:

        raise ValueError(
            "Scenario prediction alignment failed."
        )

    if (
        "Churn" in scenario_raw.columns
        and "Churn" in selected.columns
    ):

        expected_labels = (
            scenario_raw["Churn"]
            .map({"Yes": 1, "No": 0})
            .to_numpy()
        )

        if not np.array_equal(
            expected_labels,
            selected["Churn"].to_numpy(),
        ):

            raise ValueError(
                "Scenario target labels disagree."
            )

    return MonitoringBatch(
        data=selected,
        model_info=baseline_batch.model_info.copy(),
        scenario=scenario,
        labels_available=(
            "Churn" in selected.columns
        ),
    )


# ============================================================
# SINGLE-SCENARIO MONITORING
# ============================================================

def run_model_performance_monitoring(
    baseline_batch,
    current_batch,
    scenario="baseline",
    reports_dir=PERFORMANCE_REPORTS_DIR,
    config=DEFAULT_MONITORING_CONFIG,
):

    if scenario not in SUPPORTED_SCENARIOS:

        raise ValueError(
            f"Unsupported monitoring scenario: {scenario}"
        )

    baseline_data = validate_prediction_data(
        baseline_batch.data,
        config=config,
    )

    current_data = validate_prediction_data(
        current_batch.data,
        config=config,
    )

    model_info = validate_model_consistency(
        baseline_batch,
        current_batch,
    )

    baseline_metrics = calculate_performance_metrics(
        baseline_data,
        config=config,
    )

    current_metrics = calculate_performance_metrics(
        current_data,
        config=config,
    )

    alerts = evaluate_performance_alerts(
        baseline_metrics,
        current_metrics,
        config=config,
    )

    comparisons = compare_performance_metrics(
        baseline_metrics,
        current_metrics,
    )

    summary = {
        "scenario": scenario,
        "monitoring_mode": (
            "simulated_batch_monitoring"
        ),
        "baseline_partition": "validation",
        "current_partition": "validation",
        "comparison_type": (
            "overlapping_population_comparison"
        ),
        "model_info": model_info,
        "baseline_metrics": baseline_metrics,
        "current_metrics": current_metrics,
        "metric_comparisons": comparisons,
        "performance_alerts": alerts,
        "overall_status": (
            get_overall_performance_status(alerts)
        ),
        "evidently_report_generated": False,
        "evidently_metric_count": None,
        "evidently_skip_reason": None,
        "evidently_verified_metric_count": 0,
        "evidently_max_absolute_error": None,
    }

    directory = Path(reports_dir) / scenario

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    html_path = (
        directory / "performance_report.html"
    )

    json_path = (
        directory / "performance_report.json"
    )

    verification_path = (
        directory / "evidently_metric_verification.csv"
    )

    for path in (
        html_path,
        json_path,
        verification_path,
    ):

        path.unlink(missing_ok=True)

    if (
        baseline_metrics["both_classes_available"]
        and current_metrics["both_classes_available"]
    ):

        result = generate_performance_report(
            baseline_data,
            current_data,
            config=config,
        )

        output = result.dict()

        verification = verify_evidently_metrics(
            output,
            current_metrics,
        )

        result.save_html(str(html_path))

        json_path.write_text(
            result.json(),
            encoding="utf-8",
        )

        pd.DataFrame(verification).to_csv(
            verification_path,
            index=False,
        )

        errors = [
            row["absolute_error"]
            for row in verification
            if row["verified"] is True
        ]

        summary.update({
            "evidently_report_generated": True,
            "evidently_metric_count": len(
                output["metrics"]
            ),
            "evidently_verified_metric_count": len(
                errors
            ),
            "evidently_max_absolute_error": (
                max(errors)
                if errors
                else None
            ),
        })

    else:

        summary["evidently_skip_reason"] = (
            "Both batches require actual labels "
            "and both target classes."
        )

    pd.DataFrame(comparisons).to_csv(
        directory / "performance_metrics.csv",
        index=False,
    )

    pd.DataFrame(alerts).to_csv(
        directory / "performance_alerts.csv",
        index=False,
    )

    write_json_report(
        summary,
        directory / "performance_summary.json",
    )

    return summary


# ============================================================
# MULTI-SCENARIO MONITORING
# ============================================================

def run_all_performance_scenarios(
    reports_dir=PERFORMANCE_REPORTS_DIR,
    client=None,
    config=DEFAULT_MONITORING_CONFIG,
    *,
    partitions=None,
    baseline_batch=None,
):

    reports_dir = Path(reports_dir)

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if client is None:

        client = TelecomAPIClient()

    if partitions is None:
        partitions = load_monitoring_partitions()

    model_info = get_active_model_info(
        client
    )

    if baseline_batch is None:
        baseline_batch = collect_monitoring_predictions(
            raw=partitions.validation,
            client=client,
            model_info=model_info,
            scenario="baseline",
            config=config,
        )
    elif baseline_batch.model_info != model_info:
        raise ValueError("Supplied batch model metadata mismatch.")

    summaries = []

    all_alerts = []

    all_comparisons = []

    for scenario in SUPPORTED_SCENARIOS:

        scenario_raw = select_monitoring_scenario(
            partitions.validation,
            scenario=scenario,
            config=config,
        )

        current_batch = select_scenario_predictions(
            baseline_batch,
            scenario_raw,
            scenario,
        )

        summary = run_model_performance_monitoring(
            baseline_batch=baseline_batch,
            current_batch=current_batch,
            scenario=scenario,
            reports_dir=reports_dir,
            config=config,
        )

        summary["dataset_sha256"] = (
            partitions.dataset_sha256
        )

        write_json_report(
            summary,
            reports_dir
            / scenario
            / "performance_summary.json",
        )

        summaries.append(summary)

        for alert in summary["performance_alerts"]:

            all_alerts.append({
                "scenario": scenario,
                **alert,
            })

        for comparison in summary["metric_comparisons"]:

            all_comparisons.append({
                "scenario": scenario,
                **comparison,
            })

    if get_active_model_info(client) != model_info:

        raise ValueError(
            "Active model changed during monitoring."
        )

    comparison_rows = []

    for summary in summaries:

        metrics = summary["current_metrics"]

        row = {
            "scenario": summary["scenario"],
            "current_rows": metrics["rows"],
            "actual_churn_rate": metrics["actual_churn_rate"],
        }

        for metric in PERFORMANCE_METRICS:

            row[metric] = metrics[metric]

        for field in CONFUSION_MATRIX_FIELDS:

            row[field] = metrics[field]

        row["overall_status"] = (
            summary["overall_status"]
        )

        row["evidently_verified_metrics"] = (
            summary["evidently_verified_metric_count"]
        )

        comparison_rows.append(row)

    comparison = pd.DataFrame(
        comparison_rows
    )

    alerts = pd.DataFrame(all_alerts)

    metric_comparisons = pd.DataFrame(
        all_comparisons
    )

    comparison.to_csv(
        reports_dir
        / "performance_scenario_comparison.csv",
        index=False,
    )

    alerts.to_csv(
        reports_dir
        / "all_performance_alerts.csv",
        index=False,
    )

    metric_comparisons.to_csv(
        reports_dir
        / "all_performance_metric_comparisons.csv",
        index=False,
    )

    write_json_report(
        {
            "dataset_sha256": (
                partitions.dataset_sha256
            ),
            "monitoring_mode": (
                "simulated_batch_monitoring"
            ),
            "baseline_partition": "validation",
            "model_info": model_info,
            "scenario_count": len(summaries),
            "scenarios": summaries,
        },
        reports_dir
        / "performance_monitoring_summary.json",
    )

    return comparison, alerts


# ============================================================
# COMMAND-LINE EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("MODEL PERFORMANCE MONITORING")
    print("=" * 65)

    comparison, alerts = (
        run_all_performance_scenarios()
    )

    display_columns = [
        "scenario",
        "current_rows",
        "roc_auc",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "brier_score",
        "overall_status",
    ]

    print("\nPerformance comparison:")

    print(
        comparison[display_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nConfusion matrices:")

    confusion_columns = [
        "scenario",
        *CONFUSION_MATRIX_FIELDS,
    ]

    print(
        comparison[confusion_columns]
        .to_string(index=False)
    )

    print("\nPerformance degradation alerts:")

    alert_columns = [
        "scenario",
        "metric",
        "baseline_value",
        "current_value",
        "degradation",
        "status",
    ]

    print(
        alerts[alert_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nEvidently verification:")

    print(
        comparison[
            [
                "scenario",
                "evidently_verified_metrics",
            ]
        ].to_string(index=False)
    )

    print(
        "\nTotal performance metric evaluations:",
        len(comparison) * len(PERFORMANCE_METRICS),
    )

    print(
        "Total alert evaluations:",
        len(alerts),
    )

    print(
        "Reports directory:",
        PERFORMANCE_REPORTS_DIR,
    )

    print(
        "\nModel performance monitoring completed."
    )


if __name__ == "__main__":

    main()
