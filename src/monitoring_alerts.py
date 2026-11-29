"""
Unified monitoring alerts for Telecom Customer Retention.

Consolidates data quality, feature drift, prediction drift,
target drift and model performance monitoring.

Monitoring thresholds are configurable project assumptions.
Alerts do not automatically trigger retraining or promotion.
"""

import json
import math

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.monitoring_config import (
    REPORTS_DIR,
    SUMMARY_REPORTS_DIR,
    DEFAULT_MONITORING_CONFIG,
    EXPECTED_DATASET_SHA256,
    EXPECTED_FEATURE_COUNT,
    EXPECTED_TRAIN_ROWS,
    EXPECTED_VALIDATION_ROWS,
    MONITORING_MODE,
    REGISTERED_MODEL_NAME,
    MODEL_ALIAS,
)

from src.monitoring_data import (
    SUPPORTED_SCENARIOS,
    load_monitoring_partitions,
    select_monitoring_scenario,
)

from src.data_quality_monitoring import (
    assess_raw_data_quality,
    calculate_quality_status,
    write_json_report,
)

from src.drift_monitoring import (
    calculate_drift_status,
)

from src.model_performance_monitoring import (
    evaluate_performance_alerts,
)


# ============================================================
# ALERT CONFIGURATION
# ============================================================

VALID_STATUSES = (
    "PASS",
    "NOT_AVAILABLE",
    "WARNING",
    "CRITICAL",
)

STATUS_PRIORITY = {
    "PASS": 0,
    "NOT_AVAILABLE": 1,
    "WARNING": 2,
    "CRITICAL": 3,
}

MONITORING_COMPONENTS = (
    "data_quality",
    "feature_drift",
    "prediction_drift",
    "target_drift",
    "model_performance",
)

RECOMMENDED_ACTIONS = {
    "data_quality": (
        "Investigate invalid records, schema violations "
        "and upstream data ingestion."
    ),
    "feature_drift": (
        "Inspect drifted features and changes in "
        "customer population composition."
    ),
    "prediction_drift": (
        "Investigate changes in predicted probabilities "
        "and classification distributions."
    ),
    "target_drift": (
        "Investigate changes in observed churn prevalence "
        "and customer population composition."
    ),
    "model_performance": (
        "Review labeled performance, calibration and "
        "classification errors before considering retraining."
    ),
    "availability": (
        "Obtain sufficient valid records and actual "
        "target labels before completing the assessment."
    ),
}


# ============================================================
# REPORT LOADING
# ============================================================

def load_json_report(path):

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Monitoring report not found: {path}"
        )

    try:

        output = json.loads(
            path.read_text(encoding="utf-8")
        )

    except json.JSONDecodeError as exc:

        raise ValueError(
            f"Invalid monitoring JSON: {path}"
        ) from exc

    if not isinstance(output, dict):

        raise ValueError(
            f"Expected JSON object: {path}"
        )

    return output


def load_scenario_reports(
    scenario,
    reports_root=REPORTS_DIR,
):

    if scenario not in SUPPORTED_SCENARIOS:

        raise ValueError(
            f"Unsupported scenario: {scenario}"
        )

    root = Path(reports_root)

    feature_report = load_json_report(
        root
        / "drift"
        / scenario
        / "feature_drift_summary.json"
    )

    prediction_report = load_json_report(
        root
        / "drift"
        / "prediction_target"
        / scenario
        / "prediction_drift_summary.json"
    )

    performance_report = load_json_report(
        root
        / "performance"
        / scenario
        / "performance_summary.json"
    )

    return (
        feature_report,
        prediction_report,
        performance_report,
    )


# ============================================================
# VALIDATION UTILITIES
# ============================================================

def validate_status(status):

    if status not in VALID_STATUSES:

        raise ValueError(
            f"Unknown monitoring status: {status}"
        )

    return status


def validate_numeric_value(
    value,
    field_name,
    allow_none=False,
):

    if value is None and allow_none:

        return None

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):

        raise ValueError(
            f"Invalid numeric value: {field_name}"
        )

    return float(value)


def validate_rate(
    value,
    field_name,
    allow_none=False,
):

    value = validate_numeric_value(
        value,
        field_name,
        allow_none=allow_none,
    )

    if value is None:

        return None

    if not 0 <= value <= 1:

        raise ValueError(
            f"Rate outside [0, 1]: {field_name}"
        )

    return value


def validate_count(
    value,
    field_name,
):

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):

        raise ValueError(
            f"Invalid count: {field_name}"
        )

    return value


def validate_count_and_share(
    count,
    total,
    share,
    field_name,
):

    count = validate_count(
        count,
        f"{field_name}_count",
    )

    total = validate_count(
        total,
        f"{field_name}_total",
    )

    share = validate_rate(
        share,
        f"{field_name}_share",
    )

    if total == 0 or count > total:

        raise ValueError(
            f"Invalid distribution counts: {field_name}"
        )

    if not math.isclose(
        share,
        count / total,
        rel_tol=0,
        abs_tol=1e-9,
    ):

        raise ValueError(
            f"Inconsistent count and share: {field_name}"
        )

    return share


# ============================================================
# REPORT PROVENANCE VALIDATION
# ============================================================

def validate_report_provenance(
    report,
    scenario,
    dataset_sha256,
):

    if report.get("scenario") != scenario:

        raise ValueError(
            "Monitoring report scenario mismatch."
        )

    if report.get("dataset_sha256") != dataset_sha256:

        raise ValueError(
            "Monitoring dataset fingerprint mismatch."
        )

    if report.get("monitoring_mode") != MONITORING_MODE:

        raise ValueError(
            "Monitoring mode mismatch."
        )


def validate_model_metadata(model_info):

    required_fields = (
        "registered_model_name",
        "model_alias",
        "model_version",
        "model_name",
        "calibration_method",
        "classification_threshold",
        "run_id",
    )

    if not isinstance(model_info, dict):

        raise ValueError(
            "Invalid model metadata."
        )

    for field in required_fields:

        if field not in model_info:

            raise ValueError(
                f"Missing model metadata: {field}"
            )

        if model_info[field] is None:

            raise ValueError(
                f"Empty model metadata: {field}"
            )

        if field != "classification_threshold":

            if not str(model_info[field]).strip():

                raise ValueError(
                    f"Empty model metadata: {field}"
                )

    if (
        model_info["registered_model_name"]
        != REGISTERED_MODEL_NAME
    ):

        raise ValueError(
            "Unexpected registered model."
        )

    if model_info["model_alias"] != MODEL_ALIAS:

        raise ValueError(
            "Unexpected model alias."
        )

    validate_rate(
        model_info["classification_threshold"],
        "classification_threshold",
    )

    return model_info


def validate_scenario_reports(
    feature_report,
    prediction_report,
    performance_report,
    scenario,
    current_rows,
    dataset_sha256=EXPECTED_DATASET_SHA256,
):

    for report in (
        feature_report,
        prediction_report,
        performance_report,
    ):

        validate_report_provenance(
            report,
            scenario,
            dataset_sha256,
        )

    if feature_report["reference_partition"] != "train":

        raise ValueError(
            "Invalid feature drift reference partition."
        )

    if prediction_report["reference_partition"] != "train":

        raise ValueError(
            "Invalid prediction drift reference partition."
        )

    if performance_report["baseline_partition"] != "validation":

        raise ValueError(
            "Invalid performance baseline partition."
        )

    for report in (
        feature_report,
        prediction_report,
        performance_report,
    ):

        if report["current_partition"] != "validation":

            raise ValueError(
                "Invalid current monitoring partition."
            )

    if (
        feature_report["reference_rows"]
        != EXPECTED_TRAIN_ROWS
    ):

        raise ValueError(
            "Unexpected feature reference row count."
        )

    if (
        prediction_report["reference_statistics"]["total_rows"]
        != EXPECTED_TRAIN_ROWS
    ):

        raise ValueError(
            "Unexpected prediction reference row count."
        )

    if (
        performance_report["baseline_metrics"]["rows"]
        != EXPECTED_VALIDATION_ROWS
    ):

        raise ValueError(
            "Unexpected performance baseline row count."
        )

    reported_counts = (
        feature_report["current_rows"],
        prediction_report["current_statistics"]["total_rows"],
        performance_report["current_metrics"]["rows"],
    )

    for count in reported_counts:

        validate_count(count, "current_rows")

        if count != current_rows:

            raise ValueError(
                "Monitoring report row counts disagree."
            )

    prediction_model = validate_model_metadata(
        prediction_report["model_info"]
    )

    performance_model = validate_model_metadata(
        performance_report["model_info"]
    )

    if prediction_model != performance_model:

        raise ValueError(
            "Monitoring model metadata disagree."
        )

    prediction_stats = prediction_report[
        "current_statistics"
    ]

    performance_metrics = performance_report[
        "current_metrics"
    ]

    for field in (
        "mean_churn_probability",
        "predicted_churn_rate",
        "actual_churn_rate",
    ):

        prediction_value = validate_rate(
            prediction_stats[field],
            field,
            allow_none=True,
        )

        performance_value = validate_rate(
            performance_metrics[field],
            field,
            allow_none=True,
        )

        if (
            prediction_value is None
            or performance_value is None
        ):

            if prediction_value != performance_value:

                raise ValueError(
                    f"Monitoring statistics disagree: {field}"
                )

        elif not math.isclose(
            prediction_value,
            performance_value,
            rel_tol=0,
            abs_tol=1e-8,
        ):

            raise ValueError(
                f"Monitoring statistics disagree: {field}"
            )

    return prediction_model


# ============================================================
# STANDARD ALERT RECORD
# ============================================================

def create_alert(
    scenario,
    component,
    metric,
    status,
    observed_value=None,
    baseline_value=None,
    current_value=None,
    warning_threshold=None,
    critical_threshold=None,
    threshold_rule=None,
    message="",
):

    if scenario not in SUPPORTED_SCENARIOS:

        raise ValueError(
            f"Unsupported scenario: {scenario}"
        )

    if component not in MONITORING_COMPONENTS:

        raise ValueError(
            f"Unknown component: {component}"
        )

    status = validate_status(status)

    if status == "PASS":

        action = None

    elif status == "NOT_AVAILABLE":

        action = RECOMMENDED_ACTIONS[
            "availability"
        ]

    else:

        action = RECOMMENDED_ACTIONS[
            component
        ]

    return {
        "alert_id": (
            f"{scenario}:{component}:{metric}"
        ),
        "scenario": scenario,
        "component": component,
        "metric": metric,
        "status": status,
        "severity_rank": STATUS_PRIORITY[status],
        "assessment_available": (
            status != "NOT_AVAILABLE"
        ),
        "observed_value": observed_value,
        "baseline_value": baseline_value,
        "current_value": current_value,
        "warning_threshold": warning_threshold,
        "critical_threshold": critical_threshold,
        "threshold_rule": threshold_rule,
        "message": message,
        "recommended_action": action,
    }


# ============================================================
# DATA QUALITY ALERTS
# ============================================================

def build_data_quality_alerts(
    reference_quality,
    current_quality,
    scenario,
    config=DEFAULT_MONITORING_CONFIG,
):

    alerts = []

    for partition, quality in (
        ("reference", reference_quality),
        ("current", current_quality),
    ):

        total = validate_count(
            quality["total_rows"],
            "total_rows",
        )

        invalid = validate_count(
            quality["invalid_rows"],
            "invalid_rows",
        )

        rate = validate_rate(
            quality["invalid_rate"],
            "invalid_rate",
            allow_none=True,
        )

        if invalid > total:

            raise ValueError(
                "Invalid data quality counts."
            )

        if total > 0:

            if rate is None or not math.isclose(
                rate,
                invalid / total,
                rel_tol=0,
                abs_tol=1e-9,
            ):

                raise ValueError(
                    "Inconsistent invalid record rate."
                )

        if quality["structural_errors"] or total == 0:

            status = "CRITICAL"

        elif rate is None:

            status = "NOT_AVAILABLE"

        else:

            status = calculate_quality_status(
                rate,
                config=config,
            )

        alerts.append(
            create_alert(
                scenario=scenario,
                component="data_quality",
                metric=f"{partition}_invalid_record_rate",
                status=status,
                observed_value=rate,
                warning_threshold=(
                    config.invalid_records_warning
                ),
                critical_threshold=(
                    config.invalid_records_critical
                ),
                threshold_rule=(
                    "warning_gt_critical_gte"
                ),
                message=(
                    f"{partition}: {invalid} invalid "
                    f"records out of {total}."
                ),
            )
        )

        sample_status = (
            "PASS"
            if total >= config.minimum_monitoring_rows
            else "NOT_AVAILABLE"
        )

        alerts.append(
            create_alert(
                scenario=scenario,
                component="data_quality",
                metric=f"{partition}_sample_size",
                status=sample_status,
                observed_value=total,
                threshold_rule="minimum_sample_size",
                message=(
                    f"{partition}: {total} records; "
                    f"minimum required: "
                    f"{config.minimum_monitoring_rows}."
                ),
            )
        )

    return alerts


# ============================================================
# FEATURE DRIFT ALERT
# ============================================================

def build_feature_drift_alert(
    report,
    scenario,
    config=DEFAULT_MONITORING_CONFIG,
):

    if report["total_features"] != EXPECTED_FEATURE_COUNT:

        raise ValueError(
            "Unexpected monitored feature count."
        )

    share = validate_count_and_share(
        report["drifted_feature_count"],
        report["total_features"],
        report["drifted_feature_share"],
        "feature_drift",
    )

    status = calculate_drift_status(
        share,
        config=config,
    )

    return create_alert(
        scenario=scenario,
        component="feature_drift",
        metric="drifted_feature_share",
        status=status,
        observed_value=share,
        warning_threshold=config.drift_warning,
        critical_threshold=config.drift_critical,
        threshold_rule="warning_gte_critical_gte",
        message=(
            f"{report['drifted_feature_count']} of "
            f"{report['total_features']} monitored "
            f"features drifted."
        ),
    )


# ============================================================
# PREDICTION DRIFT ALERT
# ============================================================

def build_prediction_drift_alert(
    report,
    scenario,
    config=DEFAULT_MONITORING_CONFIG,
):

    if report["prediction_distribution_count"] != 3:

        raise ValueError(
            "Unexpected prediction distribution count."
        )

    share = validate_count_and_share(
        report["prediction_drift_count"],
        report["prediction_distribution_count"],
        report["prediction_drift_share"],
        "prediction_drift",
    )

    status = calculate_drift_status(
        share,
        config=config,
    )

    return create_alert(
        scenario=scenario,
        component="prediction_drift",
        metric="prediction_drift_share",
        status=status,
        observed_value=share,
        warning_threshold=config.drift_warning,
        critical_threshold=config.drift_critical,
        threshold_rule="warning_gte_critical_gte",
        message=(
            f"{report['prediction_drift_count']} of "
            f"{report['prediction_distribution_count']} "
            f"prediction distributions drifted."
        ),
    )


# ============================================================
# TARGET DRIFT ALERT
# ============================================================

def build_target_drift_alert(
    report,
    scenario,
):

    available = report["target_available"]

    detected = report["target_drift_detected"]

    if not isinstance(available, bool):

        raise ValueError(
            "Invalid target availability flag."
        )

    if not available:

        if detected not in (None, False):

            raise ValueError(
                "Unavailable target cannot exhibit drift."
            )

        if report["target_status"] != "NOT_AVAILABLE":

            raise ValueError(
                "Inconsistent target availability status."
            )

        status = "NOT_AVAILABLE"

        message = (
            "Actual target labels are unavailable "
            "for target drift comparison."
        )

    else:

        if not isinstance(detected, bool):

            raise ValueError(
                "Invalid target drift flag."
            )

        expected_status = (
            "DRIFTED"
            if detected
            else "STABLE"
        )

        if report["target_status"] != expected_status:

            raise ValueError(
                "Inconsistent target drift status."
            )

        status = (
            "WARNING"
            if detected
            else "PASS"
        )

        message = (
            "Observed churn distribution drift detected."
            if detected
            else "Observed churn distribution is stable."
        )

    baseline_rate = validate_rate(
        report["reference_statistics"]["actual_churn_rate"],
        "reference_actual_churn_rate",
        allow_none=True,
    )

    current_rate = validate_rate(
        report["current_statistics"]["actual_churn_rate"],
        "current_actual_churn_rate",
        allow_none=True,
    )

    if available and (
        baseline_rate is None
        or current_rate is None
    ):

        raise ValueError(
            "Available target drift requires actual labels."
        )

    return create_alert(
        scenario=scenario,
        component="target_drift",
        metric="target_distribution_drift",
        status=status,
        observed_value=(
            int(detected)
            if available
            else None
        ),
        baseline_value=baseline_rate,
        current_value=current_rate,
        threshold_rule="detected_drift_warning",
        message=message,
    )


# ============================================================
# MODEL PERFORMANCE ALERTS
# ============================================================

def build_model_performance_alerts(
    report,
    scenario,
    config=DEFAULT_MONITORING_CONFIG,
):

    baseline_metrics = report[
        "baseline_metrics"
    ]

    current_metrics = report[
        "current_metrics"
    ]

    for metric in (
        "roc_auc",
        "recall",
        "f1",
        "brier_score",
    ):

        validate_rate(
            baseline_metrics[metric],
            f"baseline_{metric}",
            allow_none=True,
        )

        validate_rate(
            current_metrics[metric],
            f"current_{metric}",
            allow_none=True,
        )

    evaluations = evaluate_performance_alerts(
        baseline_metrics,
        current_metrics,
        config=config,
    )

    alerts = []

    for evaluation in evaluations:

        metric = evaluation["metric"]

        degradation = evaluation["degradation"]

        if degradation is None:

            message = (
                f"{metric} degradation cannot be evaluated."
            )

        else:

            message = (
                f"{metric} degradation: "
                f"{degradation:+.6f}."
            )

        alerts.append(
            create_alert(
                scenario=scenario,
                component="model_performance",
                metric=metric,
                status=evaluation["status"],
                observed_value=degradation,
                baseline_value=(
                    evaluation["baseline_value"]
                ),
                current_value=(
                    evaluation["current_value"]
                ),
                warning_threshold=(
                    evaluation["warning_threshold"]
                ),
                critical_threshold=(
                    evaluation["critical_threshold"]
                ),
                threshold_rule=(
                    "absolute_degradation"
                ),
                message=message,
            )
        )

    return alerts


# ============================================================
# ALERT AGGREGATION
# ============================================================

def get_overall_status(statuses):

    statuses = list(statuses)

    if not statuses:

        return "NOT_AVAILABLE"

    for status in statuses:

        validate_status(status)

    return max(
        statuses,
        key=lambda status: STATUS_PRIORITY[status],
    )


def count_alert_statuses(alerts):

    counts = {
        status: 0
        for status in VALID_STATUSES
    }

    for alert in alerts:

        status = validate_status(
            alert["status"]
        )

        counts[status] += 1

    return counts


def summarize_scenario_health(
    alerts,
    scenario,
    current_rows,
):

    if not alerts:

        raise ValueError(
            "Scenario has no monitoring assessments."
        )

    alert_ids = [
        alert["alert_id"]
        for alert in alerts
    ]

    if len(alert_ids) != len(set(alert_ids)):

        raise ValueError(
            "Duplicate monitoring alert IDs."
        )

    if any(
        alert["scenario"] != scenario
        for alert in alerts
    ):

        raise ValueError(
            "Alert scenario mismatch."
        )

    counts = count_alert_statuses(
        alerts
    )

    component_statuses = {}

    for component in MONITORING_COMPONENTS:

        statuses = [
            alert["status"]
            for alert in alerts
            if alert["component"] == component
        ]

        component_statuses[component] = (
            get_overall_status(statuses)
        )

    assessment_complete = (
        counts["NOT_AVAILABLE"] == 0
        and all(
            any(
                alert["component"] == component
                for alert in alerts
            )
            for component in MONITORING_COMPONENTS
        )
    )

    overall_status = get_overall_status(
        component_statuses.values()
    )

    return {
        "scenario": scenario,
        "current_rows": current_rows,
        "data_quality_status": (
            component_statuses["data_quality"]
        ),
        "feature_drift_status": (
            component_statuses["feature_drift"]
        ),
        "prediction_drift_status": (
            component_statuses["prediction_drift"]
        ),
        "target_drift_status": (
            component_statuses["target_drift"]
        ),
        "model_performance_status": (
            component_statuses["model_performance"]
        ),
        "overall_status": overall_status,
        "assessment_complete": assessment_complete,
        "total_assessments": len(alerts),
        "pass_count": counts["PASS"],
        "warning_count": counts["WARNING"],
        "critical_count": counts["CRITICAL"],
        "unavailable_count": counts["NOT_AVAILABLE"],
        "action_required": overall_status in (
            "WARNING",
            "CRITICAL",
            "NOT_AVAILABLE",
        ),
    }


# ============================================================
# SINGLE-SCENARIO ALERT GENERATION
# ============================================================

def build_scenario_alerts(
    scenario,
    reference_quality,
    current_quality,
    feature_report,
    prediction_report,
    performance_report,
    dataset_sha256=EXPECTED_DATASET_SHA256,
    config=DEFAULT_MONITORING_CONFIG,
):

    current_rows = current_quality[
        "total_rows"
    ]

    model_info = validate_scenario_reports(
        feature_report=feature_report,
        prediction_report=prediction_report,
        performance_report=performance_report,
        scenario=scenario,
        current_rows=current_rows,
        dataset_sha256=dataset_sha256,
    )

    alerts = build_data_quality_alerts(
        reference_quality,
        current_quality,
        scenario,
        config=config,
    )

    quality_status = get_overall_status(
        alert["status"]
        for alert in alerts
    )

    # Invalid or insufficient data makes downstream
    # assessments unreliable. Do not report them as PASS.

    if quality_status != "PASS":

        blocked_metrics = (
            ("feature_drift", "drifted_feature_share"),
            ("prediction_drift", "prediction_drift_share"),
            ("target_drift", "target_distribution_drift"),
            ("model_performance", "roc_auc"),
            ("model_performance", "recall"),
            ("model_performance", "f1"),
            ("model_performance", "brier_score"),
        )

        for component, metric in blocked_metrics:

            alerts.append(
                create_alert(
                    scenario=scenario,
                    component=component,
                    metric=metric,
                    status="NOT_AVAILABLE",
                    message=(
                        "Assessment blocked by data "
                        "quality or sample size."
                    ),
                )
            )

    else:

        alerts.append(
            build_feature_drift_alert(
                feature_report,
                scenario,
                config=config,
            )
        )

        alerts.append(
            build_prediction_drift_alert(
                prediction_report,
                scenario,
                config=config,
            )
        )

        alerts.append(
            build_target_drift_alert(
                prediction_report,
                scenario,
            )
        )

        alerts.extend(
            build_model_performance_alerts(
                performance_report,
                scenario,
                config=config,
            )
        )

    summary = summarize_scenario_health(
        alerts,
        scenario,
        current_rows,
    )

    return summary, alerts, model_info


# ============================================================
# ALL-SCENARIO MONITORING HEALTH
# ============================================================

def run_unified_monitoring_alerts(
    reports_root=REPORTS_DIR,
    reports_dir=None,
    config=DEFAULT_MONITORING_CONFIG,
    *,
    partitions=None,
):
    """Aggregate reports, optionally reusing verified pipeline partitions."""

    reports_root = Path(reports_root)

    reports_dir = (
        Path(reports_dir)
        if reports_dir is not None
        else reports_root / "summary"
    )

    if partitions is None:
        partitions = load_monitoring_partitions()

    reference_quality = assess_raw_data_quality(
        partitions.reference,
        config=config,
    )

    summaries = []

    all_alerts = []

    expected_model_info = None

    for scenario in SUPPORTED_SCENARIOS:

        current_raw = select_monitoring_scenario(
            partitions.validation,
            scenario=scenario,
            config=config,
        )

        current_quality = assess_raw_data_quality(
            current_raw,
            config=config,
        )

        (
            feature_report,
            prediction_report,
            performance_report,
        ) = load_scenario_reports(
            scenario,
            reports_root=reports_root,
        )

        summary, alerts, model_info = (
            build_scenario_alerts(
                scenario=scenario,
                reference_quality=reference_quality,
                current_quality=current_quality,
                feature_report=feature_report,
                prediction_report=prediction_report,
                performance_report=performance_report,
                dataset_sha256=partitions.dataset_sha256,
                config=config,
            )
        )

        if expected_model_info is None:

            expected_model_info = model_info

        elif model_info != expected_model_info:

            raise ValueError(
                "Model metadata differ across scenarios."
            )

        summaries.append(summary)

        all_alerts.extend(alerts)

    health = pd.DataFrame(summaries)

    alerts = pd.DataFrame(all_alerts)

    if alerts["alert_id"].duplicated().any():

        raise ValueError(
            "Duplicate unified alert IDs."
        )

    alerts = (
        alerts.sort_values(
            by=[
                "severity_rank",
                "scenario",
                "component",
                "metric",
            ],
            ascending=[
                False,
                True,
                True,
                True,
            ],
        )
        .reset_index(drop=True)
    )

    counts = count_alert_statuses(
        all_alerts
    )

    overall_status = get_overall_status(
        health["overall_status"].tolist()
    )

    overall_summary = {
        "monitoring_mode": MONITORING_MODE,
        "dataset_sha256": (
            partitions.dataset_sha256
        ),
        "model_info": expected_model_info,
        "threshold_configuration": asdict(config),
        "target_drift_policy": (
            "detected_target_drift_warning"
        ),
        "scenario_count": len(summaries),
        "total_assessments": len(all_alerts),
        "status_counts": counts,
        "overall_status": overall_status,
        "assessment_complete": bool(
            health["assessment_complete"].all()
        ),
        "automatic_retraining": False,
        "automatic_model_promotion": False,
        "scenarios": summaries,
    }

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    health.to_csv(
        reports_dir
        / "scenario_health_summary.csv",
        index=False,
    )

    alerts.to_csv(
        reports_dir
        / "monitoring_alerts.csv",
        index=False,
    )

    write_json_report(
        {
            "monitoring_mode": MONITORING_MODE,
            "dataset_sha256": (
                partitions.dataset_sha256
            ),
            "model_info": expected_model_info,
            "total_assessments": len(all_alerts),
            "alerts": sorted(
                all_alerts,
                key=lambda alert: (
                    -alert["severity_rank"],
                    alert["scenario"],
                    alert["component"],
                    alert["metric"],
                ),
            ),
        },
        reports_dir
        / "monitoring_alerts.json",
    )

    write_json_report(
        overall_summary,
        reports_dir
        / "monitoring_health_summary.json",
    )

    return health, alerts, overall_summary


# ============================================================
# COMMAND-LINE EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("UNIFIED MONITORING ALERTS")
    print("=" * 65)

    health, alerts, summary = (
        run_unified_monitoring_alerts()
    )

    health_columns = [
        "scenario",
        "current_rows",
        "data_quality_status",
        "feature_drift_status",
        "prediction_drift_status",
        "target_drift_status",
        "model_performance_status",
        "overall_status",
    ]

    print("\nScenario health summary:")

    print(
        health[health_columns]
        .to_string(index=False)
    )

    active_alerts = alerts.loc[
        alerts["status"].ne("PASS")
    ]

    print("\nActive monitoring alerts:")

    print(
        active_alerts[
            [
                "scenario",
                "component",
                "metric",
                "status",
                "observed_value",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )

    print("\nAlert counts:")

    for status, count in summary[
        "status_counts"
    ].items():

        print(f"  {status}: {count}")

    print(
        "\nTotal assessments:",
        summary["total_assessments"],
    )

    print(
        "Overall monitoring status:",
        summary["overall_status"],
    )

    print(
        "Assessment complete:",
        summary["assessment_complete"],
    )

    print(
        "Reports directory:",
        SUMMARY_REPORTS_DIR,
    )

    print(
        "\nUnified monitoring alerts completed."
    )


if __name__ == "__main__":

    main()
