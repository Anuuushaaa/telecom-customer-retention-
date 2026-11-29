
"""Tests for unified monitoring alerts."""

import copy
import json

from dataclasses import replace

import pandas as pd
import pytest

from src.monitoring_config import (
    DEFAULT_MONITORING_CONFIG,
    EXPECTED_DATASET_SHA256,
    MONITORING_MODE,
)

from src.monitoring_data import (
    SUPPORTED_SCENARIOS,
    load_monitoring_partitions,
    select_monitoring_scenario,
)

from src.data_quality_monitoring import (
    assess_raw_data_quality,
)

from src.monitoring_alerts import (
    VALID_STATUSES,
    MONITORING_COMPONENTS,
    load_json_report,
    load_scenario_reports,
    validate_status,
    validate_numeric_value,
    validate_rate,
    validate_count,
    validate_count_and_share,
    validate_report_provenance,
    validate_model_metadata,
    validate_scenario_reports,
    create_alert,
    build_data_quality_alerts,
    build_feature_drift_alert,
    build_prediction_drift_alert,
    build_target_drift_alert,
    build_model_performance_alerts,
    get_overall_status,
    count_alert_statuses,
    summarize_scenario_health,
    build_scenario_alerts,
    run_unified_monitoring_alerts,
)


# ============================================================
# FIXTURES
# ============================================================

SCENARIO_RESULTS = {
    "baseline": {
        "rows": 1409,
        "feature_count": 0,
        "prediction_count": 0,
        "target_drift": False,
        "roc_auc": 0.8397065281975769,
        "recall": 0.5267379679144385,
        "f1": 0.5845697329376854,
        "brier_score": 0.13715621273017947,
    },
    "short_tenure": {
        "rows": 419,
        "feature_count": 16,
        "prediction_count": 3,
        "target_drift": True,
        "roc_auc": 0.7796139789858383,
        "recall": 0.7035175879396985,
        "f1": 0.691358024691358,
        "brier_score": 0.19087763994919635,
    },
    "month_to_month": {
        "rows": 776,
        "feature_count": 10,
        "prediction_count": 3,
        "target_drift": True,
        "roc_auc": 0.767272,
        "recall": 0.608025,
        "f1": 0.631410,
        "brier_score": 0.193401,
    },
    "fiber_optic": {
        "rows": 640,
        "feature_count": 13,
        "prediction_count": 3,
        "target_drift": True,
        "roc_auc": 0.797550,
        "recall": 0.664151,
        "f1": 0.676923,
        "brier_score": 0.181302,
    },
    "high_monthly_charges": {
        "rows": 570,
        "feature_count": 15,
        "prediction_count": 2,
        "target_drift": False,
        "roc_auc": 0.819443,
        "recall": 0.649746,
        "f1": 0.661499,
        "brier_score": 0.163531,
    },
}


@pytest.fixture(scope="module")
def partitions():

    return load_monitoring_partitions()


@pytest.fixture(scope="module")
def reference_quality(partitions):

    return assess_raw_data_quality(
        partitions.reference
    )


@pytest.fixture
def model_info():

    return {
        "registered_model_name": (
            "telecom-churn-classifier"
        ),
        "model_alias": "champion",
        "model_version": "2",
        "model_name": "xgboost",
        "calibration_method": "sigmoid",
        "classification_threshold": 0.5,
        "run_id": "mock-monitoring-run",
        "max_batch_size": 1000,
    }


def make_scenario_reports(
    scenario,
    model_info,
):

    values = SCENARIO_RESULTS[scenario]

    baseline = SCENARIO_RESULTS["baseline"]

    provenance = {
        "scenario": scenario,
        "dataset_sha256": EXPECTED_DATASET_SHA256,
        "monitoring_mode": MONITORING_MODE,
        "current_partition": "validation",
    }

    feature_report = {
        **provenance,
        "reference_partition": "train",
        "reference_rows": 4225,
        "current_rows": values["rows"],
        "total_features": 23,
        "drifted_feature_count": (
            values["feature_count"]
        ),
        "drifted_feature_share": (
            values["feature_count"] / 23
        ),
    }

    # Shared statistics are controlled fixtures.
    # They test cross-report consistency rather than
    # reproduce the actual model predictions.

    current_statistics = {
        "total_rows": values["rows"],
        "mean_churn_probability": 0.4,
        "predicted_churn_rate": 0.3,
        "actual_churn_rate": 0.35,
    }

    prediction_report = {
        **provenance,
        "reference_partition": "train",
        "model_info": copy.deepcopy(model_info),
        "reference_statistics": {
            "total_rows": 4225,
            "actual_churn_rate": 0.265,
        },
        "current_statistics": current_statistics,
        "prediction_distribution_count": 3,
        "prediction_drift_count": (
            values["prediction_count"]
        ),
        "prediction_drift_share": (
            values["prediction_count"] / 3
        ),
        "target_available": True,
        "target_drift_detected": (
            values["target_drift"]
        ),
        "target_status": (
            "DRIFTED"
            if values["target_drift"]
            else "STABLE"
        ),
    }

    performance_report = {
        **provenance,
        "baseline_partition": "validation",
        "model_info": copy.deepcopy(model_info),
        "baseline_metrics": {
            "rows": 1409,
            "roc_auc": baseline["roc_auc"],
            "recall": baseline["recall"],
            "f1": baseline["f1"],
            "brier_score": baseline["brier_score"],
        },
        "current_metrics": {
            "rows": values["rows"],
            "roc_auc": values["roc_auc"],
            "recall": values["recall"],
            "f1": values["f1"],
            "brier_score": values["brier_score"],
            "mean_churn_probability": 0.4,
            "predicted_churn_rate": 0.3,
            "actual_churn_rate": 0.35,
        },
    }

    return (
        feature_report,
        prediction_report,
        performance_report,
    )


@pytest.fixture
def short_reports(model_info):

    return make_scenario_reports(
        "short_tenure",
        model_info,
    )


@pytest.fixture
def short_quality(partitions):

    raw = select_monitoring_scenario(
        partitions.validation,
        scenario="short_tenure",
    )

    return assess_raw_data_quality(raw)


def write_fixture_reports(
    root,
    scenario,
    reports,
):

    feature, prediction, performance = reports

    paths = (
        (
            root / "drift" / scenario
            / "feature_drift_summary.json",
            feature,
        ),
        (
            root / "drift" / "prediction_target"
            / scenario
            / "prediction_drift_summary.json",
            prediction,
        ),
        (
            root / "performance" / scenario
            / "performance_summary.json",
            performance,
        ),
    )

    for path, report in paths:

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(report),
            encoding="utf-8",
        )


# ============================================================
# JSON REPORT LOADING
# ============================================================

def test_load_valid_json(tmp_path):

    path = tmp_path / "report.json"

    path.write_text(
        '{"status": "PASS"}',
        encoding="utf-8",
    )

    assert load_json_report(path) == {
        "status": "PASS"
    }


def test_missing_json(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_json_report(
            tmp_path / "missing.json"
        )


@pytest.mark.parametrize(
    "content",
    ["invalid json", "[1, 2]", "null", "42"],
)
def test_invalid_json(tmp_path, content):

    path = tmp_path / "report.json"

    path.write_text(
        content,
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_json_report(path)


def test_load_scenario_reports(
    tmp_path,
    short_reports,
):

    write_fixture_reports(
        tmp_path,
        "short_tenure",
        short_reports,
    )

    assert load_scenario_reports(
        "short_tenure",
        reports_root=tmp_path,
    ) == short_reports


def test_invalid_scenario_loading(tmp_path):

    with pytest.raises(ValueError):

        load_scenario_reports(
            "unknown",
            reports_root=tmp_path,
        )


# ============================================================
# VALIDATION UTILITIES
# ============================================================

@pytest.mark.parametrize(
    "status",
    VALID_STATUSES,
)
def test_valid_status(status):

    assert validate_status(status) == status


@pytest.mark.parametrize(
    "status",
    ["UNKNOWN", "DRIFTED", None, ""],
)
def test_invalid_status(status):

    with pytest.raises(ValueError):

        validate_status(status)


@pytest.mark.parametrize(
    "value",
    [True, False, "0.5", float("nan"),
     float("inf"), float("-inf"), None],
)
def test_invalid_numeric_value(value):

    with pytest.raises(ValueError):

        validate_numeric_value(
            value,
            "test",
        )


@pytest.mark.parametrize(
    "value",
    [-1, 0, 0.5, 1, 100],
)
def test_valid_numeric_value(value):

    assert validate_numeric_value(
        value,
        "test",
    ) == float(value)


def test_optional_numeric_value():

    assert validate_numeric_value(
        None,
        "test",
        allow_none=True,
    ) is None


@pytest.mark.parametrize(
    "value",
    [-0.01, 1.01, True, "0.5"],
)
def test_invalid_rate(value):

    with pytest.raises(ValueError):

        validate_rate(value, "test")


@pytest.mark.parametrize(
    "value",
    [0, 0.5, 1],
)
def test_valid_rate(value):

    assert validate_rate(
        value,
        "test",
    ) == float(value)


@pytest.mark.parametrize(
    "value",
    [-1, 1.5, True, "1", None],
)
def test_invalid_count(value):

    with pytest.raises(ValueError):

        validate_count(value, "test")


@pytest.mark.parametrize(
    "value",
    [0, 1, 1409],
)
def test_valid_count(value):

    assert validate_count(
        value,
        "test",
    ) == value


def test_valid_count_and_share():

    assert validate_count_and_share(
        16,
        23,
        16 / 23,
        "test",
    ) == pytest.approx(16 / 23)


@pytest.mark.parametrize(
    "count,total,share",
    [
        (1, 0, 0),
        (4, 3, 1),
        (2, 3, 0.5),
        (-1, 3, 0),
        (1, 3, -0.1),
        (1, 3, 1.1),
    ],
)
def test_invalid_count_and_share(
    count,
    total,
    share,
):

    with pytest.raises(ValueError):

        validate_count_and_share(
            count,
            total,
            share,
            "test",
        )


# ============================================================
# REPORT PROVENANCE
# ============================================================

def test_valid_provenance(short_reports):

    validate_report_provenance(
        short_reports[0],
        "short_tenure",
        EXPECTED_DATASET_SHA256,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("scenario", "baseline"),
        ("dataset_sha256", "incorrect-hash"),
        ("monitoring_mode", "production"),
    ],
)
def test_invalid_provenance(
    short_reports,
    field,
    value,
):

    report = short_reports[0]

    report[field] = value

    with pytest.raises(ValueError):

        validate_report_provenance(
            report,
            "short_tenure",
            EXPECTED_DATASET_SHA256,
        )


def test_valid_model_metadata(model_info):

    assert validate_model_metadata(
        model_info
    ) == model_info


@pytest.mark.parametrize(
    "field",
    [
        "registered_model_name",
        "model_alias",
        "model_version",
        "model_name",
        "calibration_method",
        "classification_threshold",
        "run_id",
    ],
)
def test_missing_model_metadata(
    model_info,
    field,
):

    del model_info[field]

    with pytest.raises(ValueError):

        validate_model_metadata(model_info)


@pytest.mark.parametrize(
    "field,value",
    [
        ("registered_model_name", "wrong-model"),
        ("model_alias", "challenger"),
        ("model_version", ""),
        ("run_id", None),
        ("classification_threshold", -0.1),
        ("classification_threshold", 1.1),
        ("classification_threshold", True),
    ],
)
def test_invalid_model_metadata(
    model_info,
    field,
    value,
):

    model_info[field] = value

    with pytest.raises(ValueError):

        validate_model_metadata(model_info)


def test_consistent_scenario_reports(
    short_reports,
    model_info,
):

    result = validate_scenario_reports(
        *short_reports,
        scenario="short_tenure",
        current_rows=419,
    )

    assert result == model_info


@pytest.mark.parametrize(
    "report_index,field,value",
    [
        (0, "reference_partition", "test"),
        (1, "reference_partition", "test"),
        (2, "baseline_partition", "train"),
        (0, "current_partition", "test"),
        (1, "current_partition", "test"),
        (2, "current_partition", "test"),
        (0, "reference_rows", 100),
        (0, "current_rows", 100),
    ],
)
def test_report_partition_or_count_mismatch(
    short_reports,
    report_index,
    field,
    value,
):

    short_reports[report_index][field] = value

    with pytest.raises(ValueError):

        validate_scenario_reports(
            *short_reports,
            scenario="short_tenure",
            current_rows=419,
        )


def test_prediction_reference_count_mismatch(
    short_reports,
):

    short_reports[1][
        "reference_statistics"
    ]["total_rows"] = 100

    with pytest.raises(ValueError):

        validate_scenario_reports(
            *short_reports,
            scenario="short_tenure",
            current_rows=419,
        )


def test_performance_baseline_count_mismatch(
    short_reports,
):

    short_reports[2][
        "baseline_metrics"
    ]["rows"] = 100

    with pytest.raises(ValueError):

        validate_scenario_reports(
            *short_reports,
            scenario="short_tenure",
            current_rows=419,
        )


def test_model_version_mismatch(short_reports):

    short_reports[2][
        "model_info"
    ]["model_version"] = "3"

    with pytest.raises(
        ValueError,
        match="model metadata disagree",
    ):

        validate_scenario_reports(
            *short_reports,
            scenario="short_tenure",
            current_rows=419,
        )


@pytest.mark.parametrize(
    "field",
    [
        "mean_churn_probability",
        "predicted_churn_rate",
        "actual_churn_rate",
    ],
)
def test_prediction_statistics_mismatch(
    short_reports,
    field,
):

    short_reports[2][
        "current_metrics"
    ][field] = 0.99

    with pytest.raises(
        ValueError,
        match="statistics disagree",
    ):

        validate_scenario_reports(
            *short_reports,
            scenario="short_tenure",
            current_rows=419,
        )


def test_missing_shared_statistic(
    short_reports,
):

    short_reports[2][
        "current_metrics"
    ]["actual_churn_rate"] = None

    with pytest.raises(ValueError):

        validate_scenario_reports(
            *short_reports,
            scenario="short_tenure",
            current_rows=419,
        )


# ============================================================
# STANDARD ALERT RECORDS
# ============================================================

@pytest.mark.parametrize(
    "status,rank",
    [
        ("PASS", 0),
        ("NOT_AVAILABLE", 1),
        ("WARNING", 2),
        ("CRITICAL", 3),
    ],
)
def test_alert_record(status, rank):

    alert = create_alert(
        scenario="baseline",
        component="feature_drift",
        metric="drifted_feature_share",
        status=status,
    )

    assert alert["severity_rank"] == rank

    assert alert["alert_id"] == (
        "baseline:feature_drift:"
        "drifted_feature_share"
    )

    assert alert["assessment_available"] == (
        status != "NOT_AVAILABLE"
    )

    assert (
        alert["recommended_action"] is None
    ) == (status == "PASS")


def test_invalid_alert_component():

    with pytest.raises(ValueError):

        create_alert(
            "baseline",
            "unknown",
            "test",
            "PASS",
        )


def test_invalid_alert_scenario():

    with pytest.raises(ValueError):

        create_alert(
            "unknown",
            "feature_drift",
            "test",
            "PASS",
        )


# ============================================================
# DATA QUALITY ALERTS
# ============================================================

def test_valid_data_quality(
    reference_quality,
    short_quality,
):

    alerts = build_data_quality_alerts(
        reference_quality,
        short_quality,
        "short_tenure",
    )

    assert len(alerts) == 4

    assert all(
        alert["status"] == "PASS"
        for alert in alerts
    )


@pytest.mark.parametrize(
    "invalid_rows,expected",
    [
        (1, "WARNING"),
        (4, "WARNING"),
        (5, "CRITICAL"),
        (10, "CRITICAL"),
    ],
)
def test_invalid_record_thresholds(
    partitions,
    reference_quality,
    invalid_rows,
    expected,
):

    raw = partitions.validation.head(100).copy()

    column = raw.columns.get_loc(
        "MonthlyCharges"
    )

    raw.iloc[:invalid_rows, column] = -1

    quality = assess_raw_data_quality(raw)

    alerts = build_data_quality_alerts(
        reference_quality,
        quality,
        "baseline",
    )

    current = next(
        alert
        for alert in alerts
        if alert["metric"] == (
            "current_invalid_record_rate"
        )
    )

    assert current["status"] == expected

    assert current["observed_value"] == (
        pytest.approx(invalid_rows / 100)
    )


def test_structural_quality_failure(
    partitions,
    reference_quality,
):

    raw = partitions.validation.head(100).drop(
        columns=["Contract"]
    )

    quality = assess_raw_data_quality(raw)

    alerts = build_data_quality_alerts(
        reference_quality,
        quality,
        "baseline",
    )

    assert get_overall_status(
        alert["status"]
        for alert in alerts
    ) == "CRITICAL"


def test_insufficient_sample_size(
    partitions,
    reference_quality,
):

    quality = assess_raw_data_quality(
        partitions.validation.head(99)
    )

    alerts = build_data_quality_alerts(
        reference_quality,
        quality,
        "baseline",
    )

    sample_alert = next(
        alert
        for alert in alerts
        if alert["metric"] == "current_sample_size"
    )

    assert sample_alert["status"] == (
        "NOT_AVAILABLE"
    )


def test_inconsistent_quality_counts(
    reference_quality,
    short_quality,
):

    short_quality["invalid_rows"] = 500

    with pytest.raises(ValueError):

        build_data_quality_alerts(
            reference_quality,
            short_quality,
            "short_tenure",
        )


def test_inconsistent_quality_rate(
    reference_quality,
    short_quality,
):

    short_quality["invalid_rate"] = 0.5

    with pytest.raises(ValueError):

        build_data_quality_alerts(
            reference_quality,
            short_quality,
            "short_tenure",
        )


# ============================================================
# FEATURE DRIFT ALERTS
# ============================================================

@pytest.mark.parametrize(
    "count,expected",
    [
        (0, "PASS"),
        (6, "PASS"),
        (7, "WARNING"),
        (11, "WARNING"),
        (12, "CRITICAL"),
        (23, "CRITICAL"),
    ],
)
def test_feature_drift_thresholds(
    count,
    expected,
):

    report = {
        "total_features": 23,
        "drifted_feature_count": count,
        "drifted_feature_share": count / 23,
    }

    alert = build_feature_drift_alert(
        report,
        "baseline",
    )

    assert alert["status"] == expected


def test_wrong_feature_count(short_reports):

    report = short_reports[0]

    report["total_features"] = 24

    with pytest.raises(ValueError):

        build_feature_drift_alert(
            report,
            "short_tenure",
        )


def test_custom_drift_threshold(short_reports):

    config = replace(
        DEFAULT_MONITORING_CONFIG,
        drift_warning=0.70,
        drift_critical=0.90,
    )

    alert = build_feature_drift_alert(
        short_reports[0],
        "short_tenure",
        config=config,
    )

    assert alert["status"] == "PASS"


# ============================================================
# PREDICTION DRIFT ALERTS
# ============================================================

@pytest.mark.parametrize(
    "count,expected",
    [
        (0, "PASS"),
        (1, "WARNING"),
        (2, "CRITICAL"),
        (3, "CRITICAL"),
    ],
)
def test_prediction_drift_thresholds(
    count,
    expected,
):

    report = {
        "prediction_distribution_count": 3,
        "prediction_drift_count": count,
        "prediction_drift_share": count / 3,
    }

    alert = build_prediction_drift_alert(
        report,
        "baseline",
    )

    assert alert["status"] == expected


def test_wrong_prediction_distribution_count(
    short_reports,
):

    report = short_reports[1]

    report["prediction_distribution_count"] = 4

    with pytest.raises(ValueError):

        build_prediction_drift_alert(
            report,
            "short_tenure",
        )


# ============================================================
# TARGET DRIFT ALERTS
# ============================================================

@pytest.mark.parametrize(
    "detected,expected",
    [
        (False, "PASS"),
        (True, "WARNING"),
    ],
)
def test_target_drift_status(
    short_reports,
    detected,
    expected,
):

    report = short_reports[1]

    report["target_drift_detected"] = detected

    report["target_status"] = (
        "DRIFTED"
        if detected
        else "STABLE"
    )

    alert = build_target_drift_alert(
        report,
        "short_tenure",
    )

    assert alert["status"] == expected


def test_target_unavailable(short_reports):

    report = short_reports[1]

    report["target_available"] = False

    report["target_drift_detected"] = None

    report["target_status"] = "NOT_AVAILABLE"

    report["current_statistics"][
        "actual_churn_rate"
    ] = None

    alert = build_target_drift_alert(
        report,
        "short_tenure",
    )

    assert alert["status"] == "NOT_AVAILABLE"

    assert alert["observed_value"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_available", "true"),
        ("target_drift_detected", "true"),
        ("target_status", "STABLE"),
    ],
)
def test_invalid_target_flags(
    short_reports,
    field,
    value,
):

    report = short_reports[1]

    report[field] = value

    with pytest.raises(ValueError):

        build_target_drift_alert(
            report,
            "short_tenure",
        )


def test_unavailable_target_detected(
    short_reports,
):

    report = short_reports[1]

    report["target_available"] = False

    with pytest.raises(ValueError):

        build_target_drift_alert(
            report,
            "short_tenure",
        )


def test_target_missing_actual_rate(
    short_reports,
):

    report = short_reports[1]

    report["current_statistics"][
        "actual_churn_rate"
    ] = None

    with pytest.raises(ValueError):

        build_target_drift_alert(
            report,
            "short_tenure",
        )


# ============================================================
# MODEL PERFORMANCE ALERTS
# ============================================================

def test_short_tenure_performance_alerts(
    short_reports,
):

    alerts = build_model_performance_alerts(
        short_reports[2],
        "short_tenure",
    )

    assert len(alerts) == 4

    statuses = {
        alert["metric"]: alert["status"]
        for alert in alerts
    }

    assert statuses == {
        "roc_auc": "CRITICAL",
        "recall": "PASS",
        "f1": "PASS",
        "brier_score": "CRITICAL",
    }


def test_unavailable_performance_alert(
    short_reports,
):

    report = short_reports[2]

    report["current_metrics"]["roc_auc"] = None

    alerts = build_model_performance_alerts(
        report,
        "short_tenure",
    )

    auc = next(
        alert
        for alert in alerts
        if alert["metric"] == "roc_auc"
    )

    assert auc["status"] == "NOT_AVAILABLE"

    assert auc["observed_value"] is None


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, True, float("nan")],
)
def test_invalid_performance_metric(
    short_reports,
    value,
):

    short_reports[2][
        "current_metrics"
    ]["roc_auc"] = value

    with pytest.raises(ValueError):

        build_model_performance_alerts(
            short_reports[2],
            "short_tenure",
        )


# ============================================================
# SEVERITY AGGREGATION
# ============================================================

@pytest.mark.parametrize(
    "statuses,expected",
    [
        ([], "NOT_AVAILABLE"),
        (["PASS"], "PASS"),
        (["PASS", "PASS"], "PASS"),
        (["PASS", "NOT_AVAILABLE"], "NOT_AVAILABLE"),
        (["PASS", "WARNING"], "WARNING"),
        (["WARNING", "NOT_AVAILABLE"], "WARNING"),
        (["WARNING", "CRITICAL"], "CRITICAL"),
        (["CRITICAL", "NOT_AVAILABLE"], "CRITICAL"),
    ],
)
def test_severity_aggregation(
    statuses,
    expected,
):

    assert get_overall_status(
        statuses
    ) == expected


def test_unknown_severity():

    with pytest.raises(ValueError):

        get_overall_status(
            ["PASS", "UNKNOWN"]
        )


def test_count_alert_statuses():

    alerts = [
        {"status": "PASS"},
        {"status": "PASS"},
        {"status": "WARNING"},
        {"status": "CRITICAL"},
    ]

    assert count_alert_statuses(alerts) == {
        "PASS": 2,
        "NOT_AVAILABLE": 0,
        "WARNING": 1,
        "CRITICAL": 1,
    }


def test_missing_component_is_unavailable():

    alert = create_alert(
        "baseline",
        "feature_drift",
        "test",
        "PASS",
    )

    summary = summarize_scenario_health(
        [alert],
        "baseline",
        1409,
    )

    assert summary["overall_status"] == (
        "NOT_AVAILABLE"
    )

    assert summary["assessment_complete"] is False


def test_duplicate_alert_ids():

    alert = create_alert(
        "baseline",
        "feature_drift",
        "test",
        "PASS",
    )

    with pytest.raises(ValueError):

        summarize_scenario_health(
            [alert, alert],
            "baseline",
            1409,
        )


def test_alert_scenario_mismatch():

    alert = create_alert(
        "short_tenure",
        "feature_drift",
        "test",
        "PASS",
    )

    with pytest.raises(ValueError):

        summarize_scenario_health(
            [alert],
            "baseline",
            1409,
        )


def test_empty_scenario_alerts():

    with pytest.raises(ValueError):

        summarize_scenario_health(
            [],
            "baseline",
            1409,
        )


# ============================================================
# SCENARIO HEALTH INTEGRATION
# ============================================================

@pytest.mark.parametrize(
    "scenario,expected,pass_count,warnings,critical",
    [
        ("baseline", "PASS", 11, 0, 0),
        ("short_tenure", "CRITICAL", 6, 1, 4),
        ("month_to_month", "CRITICAL", 6, 2, 3),
        ("fiber_optic", "CRITICAL", 6, 3, 2),
        ("high_monthly_charges", "CRITICAL", 8, 1, 2),
    ],
)
def test_scenario_health(
    partitions,
    reference_quality,
    model_info,
    scenario,
    expected,
    pass_count,
    warnings,
    critical,
):

    raw = select_monitoring_scenario(
        partitions.validation,
        scenario=scenario,
    )

    current_quality = assess_raw_data_quality(raw)

    feature, prediction, performance = (
        make_scenario_reports(
            scenario,
            model_info,
        )
    )

    summary, alerts, observed_model = (
        build_scenario_alerts(
            scenario=scenario,
            reference_quality=reference_quality,
            current_quality=current_quality,
            feature_report=feature,
            prediction_report=prediction,
            performance_report=performance,
        )
    )

    assert len(alerts) == 11

    assert summary["overall_status"] == expected

    assert summary["pass_count"] == pass_count

    assert summary["warning_count"] == warnings

    assert summary["critical_count"] == critical

    assert summary["unavailable_count"] == 0

    assert summary["assessment_complete"] is True

    assert observed_model == model_info

    assert {
        alert["component"]
        for alert in alerts
    } == set(MONITORING_COMPONENTS)


def test_invalid_quality_blocks_downstream(
    partitions,
    reference_quality,
    short_reports,
):

    raw = select_monitoring_scenario(
        partitions.validation,
        scenario="short_tenure",
    ).copy()

    raw.loc[0, "MonthlyCharges"] = -1

    quality = assess_raw_data_quality(raw)

    summary, alerts, _ = build_scenario_alerts(
        "short_tenure",
        reference_quality,
        quality,
        *short_reports,
    )

    assert summary["overall_status"] == "WARNING"

    assert summary["assessment_complete"] is False

    assert summary["unavailable_count"] == 7

    assert all(
        alert["status"] == "NOT_AVAILABLE"
        for alert in alerts
        if alert["component"] != "data_quality"
    )


def test_missing_labels_with_critical_drift(
    reference_quality,
    short_quality,
    short_reports,
):

    feature, prediction, performance = (
        short_reports
    )

    prediction["target_available"] = False

    prediction["target_drift_detected"] = None

    prediction["target_status"] = "NOT_AVAILABLE"

    prediction["current_statistics"][
        "actual_churn_rate"
    ] = None

    performance["current_metrics"][
        "actual_churn_rate"
    ] = None

    for metric in (
        "roc_auc",
        "recall",
        "f1",
        "brier_score",
    ):

        performance["current_metrics"][
            metric
        ] = None

    summary, _, _ = build_scenario_alerts(
        "short_tenure",
        reference_quality,
        short_quality,
        feature,
        prediction,
        performance,
    )

    assert summary["overall_status"] == "CRITICAL"

    assert summary["assessment_complete"] is False

    assert summary["unavailable_count"] == 5


# ============================================================
# COMPLETE ALERT PIPELINE
# ============================================================

@pytest.fixture(scope="module")
def unified_results(tmp_path_factory):

    root = tmp_path_factory.mktemp(
        "monitoring_reports"
    )

    model = {
        "registered_model_name": (
            "telecom-churn-classifier"
        ),
        "model_alias": "champion",
        "model_version": "2",
        "model_name": "xgboost",
        "calibration_method": "sigmoid",
        "classification_threshold": 0.5,
        "run_id": "mock-monitoring-run",
        "max_batch_size": 1000,
    }

    for scenario in SUPPORTED_SCENARIOS:

        reports = make_scenario_reports(
            scenario,
            model,
        )

        write_fixture_reports(
            root,
            scenario,
            reports,
        )

    output = root / "summary"

    health, alerts, summary = (
        run_unified_monitoring_alerts(
            reports_root=root,
            reports_dir=output,
        )
    )

    return output, health, alerts, summary


def test_unified_scenario_count(unified_results):

    _, health, _, summary = unified_results

    assert len(health) == 5

    assert summary["scenario_count"] == 5


def test_unified_assessment_count(unified_results):

    _, _, alerts, summary = unified_results

    assert len(alerts) == 55

    assert summary["total_assessments"] == 55


def test_unified_status_counts(unified_results):

    _, _, _, summary = unified_results

    assert summary["status_counts"] == {
        "PASS": 37,
        "NOT_AVAILABLE": 0,
        "WARNING": 7,
        "CRITICAL": 11,
    }


def test_unified_overall_status(unified_results):

    _, _, _, summary = unified_results

    assert summary["overall_status"] == "CRITICAL"

    assert summary["assessment_complete"] is True


def test_unified_alert_ids(unified_results):

    _, _, alerts, _ = unified_results

    assert alerts["alert_id"].is_unique


def test_unified_alert_sorting(unified_results):

    _, _, alerts, _ = unified_results

    assert alerts[
        "severity_rank"
    ].is_monotonic_decreasing


def test_no_automatic_retraining(unified_results):

    _, _, _, summary = unified_results

    assert summary["automatic_retraining"] is False

    assert summary[
        "automatic_model_promotion"
    ] is False


def test_unified_dataset_provenance(unified_results):

    _, _, _, summary = unified_results

    assert summary["dataset_sha256"] == (
        EXPECTED_DATASET_SHA256
    )

    assert summary["monitoring_mode"] == (
        MONITORING_MODE
    )


def test_unified_threshold_configuration(
    unified_results,
):

    _, _, _, summary = unified_results

    config = summary[
        "threshold_configuration"
    ]

    assert config["drift_warning"] == 0.3

    assert config["drift_critical"] == 0.5

    assert config["minimum_monitoring_rows"] == 100


# ============================================================
# REPORT EXPORT TESTS
# ============================================================

def test_unified_report_file_count(
    unified_results,
):

    output, _, _, _ = unified_results

    assert len(
        list(output.glob("*"))
    ) == 4


@pytest.mark.parametrize(
    "filename",
    [
        "monitoring_alerts.csv",
        "monitoring_alerts.json",
        "scenario_health_summary.csv",
        "monitoring_health_summary.json",
    ],
)
def test_unified_report_exists(
    unified_results,
    filename,
):

    output, _, _, _ = unified_results

    path = output / filename

    assert path.is_file()

    assert path.stat().st_size > 0


def test_health_csv(unified_results):

    output, health, _, _ = unified_results

    exported = pd.read_csv(
        output / "scenario_health_summary.csv"
    )

    pd.testing.assert_frame_equal(
        exported,
        health,
        check_dtype=False,
    )


def test_alert_csv(unified_results):

    output, _, alerts, _ = unified_results

    exported = pd.read_csv(
        output / "monitoring_alerts.csv"
    )

    assert len(exported) == len(alerts)

    assert exported["alert_id"].tolist() == (
        alerts["alert_id"].tolist()
    )

    assert exported["status"].tolist() == (
        alerts["status"].tolist()
    )


def test_alert_json(unified_results):

    output, _, alerts, _ = unified_results

    report = load_json_report(
        output / "monitoring_alerts.json"
    )

    assert report["total_assessments"] == 55

    assert len(report["alerts"]) == 55

    assert [
        alert["alert_id"]
        for alert in report["alerts"]
    ] == alerts["alert_id"].tolist()


def test_health_summary_json(unified_results):

    output, _, _, summary = unified_results

    report = load_json_report(
        output / "monitoring_health_summary.json"
    )

    assert report == summary


def test_missing_reports_fail(tmp_path):

    with pytest.raises(FileNotFoundError):

        run_unified_monitoring_alerts(
            reports_root=tmp_path,
            reports_dir=tmp_path / "summary",
        )


def test_cross_scenario_model_mismatch(
    tmp_path,
    model_info,
):

    for scenario in SUPPORTED_SCENARIOS:

        model = copy.deepcopy(model_info)

        if scenario == "short_tenure":

            model["model_version"] = "3"

        reports = make_scenario_reports(
            scenario,
            model,
        )

        write_fixture_reports(
            tmp_path,
            scenario,
            reports,
        )

    with pytest.raises(
        ValueError,
        match="metadata differ across scenarios",
    ):

        run_unified_monitoring_alerts(
            reports_root=tmp_path,
            reports_dir=tmp_path / "summary",
        )
