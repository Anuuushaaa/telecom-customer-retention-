
"""Tests for model performance monitoring."""

import copy
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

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

from src.monitoring_config import (
    DEFAULT_MONITORING_CONFIG,
)

from src.monitoring_data import (
    MonitoringBatch,
    SUPPORTED_SCENARIOS,
    load_monitoring_partitions,
    select_monitoring_scenario,
)

from src.model_performance_monitoring import (
    PERFORMANCE_METRICS,
    CONFUSION_MATRIX_FIELDS,
    EVIDENTLY_METRIC_MAPPING,
    calculate_performance_metrics,
    get_performance_alert_rules,
    validate_performance_value,
    calculate_metric_degradation,
    classify_performance_degradation,
    evaluate_performance_alerts,
    get_overall_performance_status,
    compare_performance_metrics,
    generate_performance_report,
    verify_evidently_metrics,
    select_scenario_predictions,
    run_model_performance_monitoring,
    run_all_performance_scenarios,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def partitions():

    return load_monitoring_partitions()


def make_model_info():

    return {
        "registered_model_name": "telecom-churn-classifier",
        "model_alias": "champion",
        "model_version": "2",
        "model_name": "xgboost",
        "calibration_method": "sigmoid",
        "classification_threshold": 0.5,
        "run_id": "mock-performance-run",
        "max_batch_size": 1000,
    }


def make_mock_batch(
    raw,
    scenario="baseline",
    model_info=None,
    labels_available=True,
):

    if model_info is None:

        model_info = make_model_info()

    tenure = pd.to_numeric(
        raw["tenure"]
    ).to_numpy(dtype=float)

    probability = np.clip(
        0.85 - tenure / 100,
        0.05,
        0.95,
    )

    raw_probability = np.clip(
        probability + 0.1,
        0,
        1,
    )

    threshold = model_info[
        "classification_threshold"
    ]

    data = pd.DataFrame({
        "customerID": raw["customerID"].to_numpy(),
        "raw_churn_probability": raw_probability,
        "churn_probability": probability,
        "prediction": (
            probability >= threshold
        ).astype(int),
        "classification_threshold": threshold,
        "model_name": model_info["model_name"],
        "calibration_method": (
            model_info["calibration_method"]
        ),
        "model_version": model_info["model_version"],
        "model_run_id": model_info["run_id"],
    })

    if labels_available:

        data["Churn"] = (
            raw["Churn"]
            .map({"Yes": 1, "No": 0})
            .to_numpy()
        )

    return MonitoringBatch(
        data=data,
        model_info=copy.deepcopy(model_info),
        scenario=scenario,
        labels_available=labels_available,
    )


@pytest.fixture
def baseline_batch(partitions):

    return make_mock_batch(
        partitions.validation
    )


@pytest.fixture
def short_tenure_batch(
    partitions,
    baseline_batch,
):

    raw = select_monitoring_scenario(
        partitions.validation,
        scenario="short_tenure",
    )

    return select_scenario_predictions(
        baseline_batch,
        raw,
        "short_tenure",
    )


@pytest.fixture
def unlabeled_batch(partitions):

    return make_mock_batch(
        partitions.validation,
        labels_available=False,
    )


@pytest.fixture
def baseline_metrics(baseline_batch):

    return calculate_performance_metrics(
        baseline_batch.data
    )


@pytest.fixture
def current_metrics(short_tenure_batch):

    return calculate_performance_metrics(
        short_tenure_batch.data
    )


@pytest.fixture(scope="module")
def evidently_output(partitions):

    baseline = make_mock_batch(
        partitions.validation
    )

    raw = select_monitoring_scenario(
        partitions.validation,
        scenario="short_tenure",
    )

    current = select_scenario_predictions(
        baseline,
        raw,
        "short_tenure",
    )

    result = generate_performance_report(
        baseline.data,
        current.data,
    )

    expected = calculate_performance_metrics(
        current.data
    )

    return result.dict(), expected


# ============================================================
# PERFORMANCE METRIC CALCULATIONS
# ============================================================

@pytest.mark.parametrize(
    "metric,calculator",
    [
        ("roc_auc", roc_auc_score),
        ("average_precision", average_precision_score),
        ("brier_score", brier_score_loss),
        ("log_loss", log_loss),
    ],
)
def test_probability_metrics(
    baseline_batch,
    baseline_metrics,
    metric,
    calculator,
):

    data = baseline_batch.data

    expected = calculator(
        data["Churn"],
        data["churn_probability"],
    )

    assert baseline_metrics[metric] == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "metric,calculator",
    [
        ("accuracy", accuracy_score),
        ("balanced_accuracy", balanced_accuracy_score),
        ("precision", precision_score),
        ("recall", recall_score),
        ("f1", f1_score),
    ],
)
def test_classification_metrics(
    baseline_batch,
    baseline_metrics,
    metric,
    calculator,
):

    data = baseline_batch.data

    expected = calculator(
        data["Churn"],
        data["prediction"],
    )

    assert baseline_metrics[metric] == pytest.approx(
        expected
    )


def test_all_metrics_available(baseline_metrics):

    assert baseline_metrics[
        "availability_status"
    ] == "AVAILABLE"

    assert baseline_metrics[
        "both_classes_available"
    ] is True

    assert all(
        baseline_metrics[metric] is not None
        for metric in PERFORMANCE_METRICS
    )


def test_baseline_row_count(baseline_metrics):

    assert baseline_metrics["rows"] == 1409


def test_actual_class_counts(baseline_metrics):

    assert baseline_metrics[
        "positive_count"
    ] == 374

    assert baseline_metrics[
        "negative_count"
    ] == 1035


def test_actual_churn_rate(baseline_metrics):

    assert baseline_metrics[
        "actual_churn_rate"
    ] == pytest.approx(374 / 1409)


def test_predicted_churn_rate(
    baseline_batch,
    baseline_metrics,
):

    assert baseline_metrics[
        "predicted_churn_rate"
    ] == pytest.approx(
        baseline_batch.data["prediction"].mean()
    )


def test_mean_churn_probability(
    baseline_batch,
    baseline_metrics,
):

    assert baseline_metrics[
        "mean_churn_probability"
    ] == pytest.approx(
        baseline_batch.data["churn_probability"].mean()
    )


def test_confusion_matrix(
    baseline_batch,
    baseline_metrics,
):

    data = baseline_batch.data

    expected = confusion_matrix(
        data["Churn"],
        data["prediction"],
        labels=[0, 1],
    ).ravel()

    observed = [
        baseline_metrics[field]
        for field in CONFUSION_MATRIX_FIELDS
    ]

    assert observed == expected.tolist()


def test_confusion_matrix_total(baseline_metrics):

    assert sum(
        baseline_metrics[field]
        for field in CONFUSION_MATRIX_FIELDS
    ) == baseline_metrics["rows"]


def test_specificity(baseline_metrics):

    tn = baseline_metrics["true_negatives"]

    fp = baseline_metrics["false_positives"]

    assert baseline_metrics[
        "specificity"
    ] == pytest.approx(tn / (tn + fp))


def test_false_positive_rate(baseline_metrics):

    assert baseline_metrics[
        "false_positive_rate"
    ] == pytest.approx(
        1 - baseline_metrics["specificity"]
    )


def test_false_negative_rate(baseline_metrics):

    assert baseline_metrics[
        "false_negative_rate"
    ] == pytest.approx(
        1 - baseline_metrics["recall"]
    )


def test_no_input_mutation(baseline_batch):

    original = baseline_batch.data.copy(
        deep=True
    )

    calculate_performance_metrics(
        baseline_batch.data
    )

    pd.testing.assert_frame_equal(
        original,
        baseline_batch.data,
    )


# ============================================================
# MISSING LABELS AND SINGLE-CLASS DATA
# ============================================================

def test_unlabeled_performance(unlabeled_batch):

    metrics = calculate_performance_metrics(
        unlabeled_batch.data
    )

    assert metrics["labels_available"] is False

    assert metrics[
        "availability_status"
    ] == "NOT_AVAILABLE"

    assert metrics["actual_churn_rate"] is None

    assert metrics["positive_count"] is None

    assert metrics["negative_count"] is None

    assert metrics[
        "predicted_churn_rate"
    ] is not None


@pytest.mark.parametrize(
    "metric",
    PERFORMANCE_METRICS,
)
def test_unlabeled_metrics_unavailable(
    unlabeled_batch,
    metric,
):

    metrics = calculate_performance_metrics(
        unlabeled_batch.data
    )

    assert metrics[metric] is None


@pytest.mark.parametrize(
    "field",
    CONFUSION_MATRIX_FIELDS,
)
def test_unlabeled_confusion_matrix(
    unlabeled_batch,
    field,
):

    metrics = calculate_performance_metrics(
        unlabeled_batch.data
    )

    assert metrics[field] is None


@pytest.mark.parametrize(
    "label",
    [0, 1],
)
def test_single_class_population(
    baseline_batch,
    label,
):

    data = baseline_batch.data.loc[
        baseline_batch.data["Churn"].eq(label)
    ].copy()

    metrics = calculate_performance_metrics(data)

    assert metrics[
        "availability_status"
    ] == "PARTIALLY_AVAILABLE"

    assert metrics[
        "both_classes_available"
    ] is False

    assert metrics["roc_auc"] is None

    assert metrics["average_precision"] is None

    assert metrics["balanced_accuracy"] is None

    assert metrics["accuracy"] is not None

    assert metrics["brier_score"] is not None

    assert metrics["log_loss"] is not None


def test_no_positive_targets(baseline_batch):

    data = baseline_batch.data.loc[
        baseline_batch.data["Churn"].eq(0)
    ]

    metrics = calculate_performance_metrics(data)

    assert metrics["recall"] is None

    assert metrics["false_negative_rate"] is None


def test_no_negative_targets(baseline_batch):

    data = baseline_batch.data.loc[
        baseline_batch.data["Churn"].eq(1)
    ]

    metrics = calculate_performance_metrics(data)

    assert metrics["specificity"] is None

    assert metrics["false_positive_rate"] is None


def test_no_predicted_positives(baseline_batch):

    data = baseline_batch.data.copy()

    data["prediction"] = 0

    data["churn_probability"] = 0.1

    metrics = calculate_performance_metrics(data)

    assert metrics["precision"] is None

    assert metrics["recall"] == 0

    assert metrics["f1"] == 0


def test_undefined_f1(baseline_batch):

    data = baseline_batch.data.loc[
        baseline_batch.data["Churn"].eq(0)
    ].copy()

    data["prediction"] = 0

    data["churn_probability"] = 0.1

    metrics = calculate_performance_metrics(data)

    assert metrics["f1"] is None


def test_insufficient_records(baseline_batch):

    with pytest.raises(ValueError):

        calculate_performance_metrics(
            baseline_batch.data.head(99)
        )


def test_invalid_target_labels(baseline_batch):

    data = baseline_batch.data.copy()

    data.loc[0, "Churn"] = 2

    with pytest.raises(ValueError):

        calculate_performance_metrics(data)


# ============================================================
# PERFORMANCE ALERT RULES
# ============================================================

def test_default_alert_rules():

    rules = get_performance_alert_rules()

    assert set(rules) == {
        "roc_auc",
        "recall",
        "f1",
        "brier_score",
    }

    assert rules["roc_auc"]["warning"] == 0.03

    assert rules["roc_auc"]["critical"] == 0.05

    assert rules["brier_score"]["warning"] == 0.02

    assert rules["brier_score"]["critical"] == 0.05


def test_custom_alert_rules():

    config = replace(
        DEFAULT_MONITORING_CONFIG,
        roc_auc_warning=0.02,
        roc_auc_critical=0.04,
    )

    rules = get_performance_alert_rules(
        config=config
    )

    assert rules["roc_auc"]["warning"] == 0.02

    assert rules["roc_auc"]["critical"] == 0.04


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        "0.5",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_performance_values(value):

    with pytest.raises(ValueError):

        validate_performance_value(value)


@pytest.mark.parametrize(
    "value",
    [0, 0.5, 1, np.float64(0.5)],
)
def test_valid_performance_values(value):

    assert validate_performance_value(
        value
    ) == float(value)


def test_missing_performance_value():

    assert validate_performance_value(None) is None


# ============================================================
# DEGRADATION CALCULATIONS
# ============================================================

@pytest.mark.parametrize(
    "baseline,current,direction,expected",
    [
        (0.8, 0.7, "higher_is_better", 0.1),
        (0.7, 0.8, "higher_is_better", -0.1),
        (0.1, 0.2, "lower_is_better", 0.1),
        (0.2, 0.1, "lower_is_better", -0.1),
        (0.8, 0.8, "higher_is_better", 0.0),
    ],
)
def test_metric_degradation(
    baseline,
    current,
    direction,
    expected,
):

    result = calculate_metric_degradation(
        baseline,
        current,
        direction,
    )

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "baseline,current",
    [
        (None, 0.5),
        (0.5, None),
        (None, None),
    ],
)
def test_unavailable_degradation(
    baseline,
    current,
):

    assert calculate_metric_degradation(
        baseline,
        current,
        "higher_is_better",
    ) is None


def test_invalid_metric_direction():

    with pytest.raises(ValueError):

        calculate_metric_degradation(
            0.8,
            0.7,
            "invalid",
        )


@pytest.mark.parametrize(
    "degradation,expected",
    [
        (-0.1, "PASS"),
        (0.0, "PASS"),
        (0.0299, "PASS"),
        (0.03, "WARNING"),
        (0.04, "WARNING"),
        (0.0499, "WARNING"),
        (0.05, "CRITICAL"),
        (0.1, "CRITICAL"),
        (None, "NOT_AVAILABLE"),
    ],
)
def test_degradation_status(
    degradation,
    expected,
):

    assert classify_performance_degradation(
        degradation,
        warning_threshold=0.03,
        critical_threshold=0.05,
    ) == expected


def test_floating_point_threshold():

    degradation = 0.8 - 0.75

    assert classify_performance_degradation(
        degradation,
        0.03,
        0.05,
    ) == "CRITICAL"


@pytest.mark.parametrize(
    "warning,critical",
    [
        (-0.1, 0.05),
        (0.05, 0.03),
        (0.05, 0.05),
        (0.03, 1.1),
        (None, 0.05),
        (0.03, None),
    ],
)
def test_invalid_alert_thresholds(
    warning,
    critical,
):

    with pytest.raises(ValueError):

        classify_performance_degradation(
            0.04,
            warning,
            critical,
        )


# ============================================================
# ALERT EVALUATION
# ============================================================

def test_identical_performance_passes(
    baseline_metrics,
):

    alerts = evaluate_performance_alerts(
        baseline_metrics,
        baseline_metrics,
    )

    assert len(alerts) == 4

    assert all(
        alert["status"] == "PASS"
        for alert in alerts
    )

    assert all(
        alert["degradation"] == 0
        for alert in alerts
    )


def test_observed_short_tenure_alerts():

    # Regression expectations from the verified live run.
    baseline = {
        "roc_auc": 0.8397065281975769,
        "recall": 0.5267379679144385,
        "f1": 0.5845697329376854,
        "brier_score": 0.13715621273017947,
    }

    current = {
        "roc_auc": 0.7796139789858383,
        "recall": 0.7035175879396985,
        "f1": 0.691358024691358,
        "brier_score": 0.19087763994919635,
    }

    alerts = evaluate_performance_alerts(
        baseline,
        current,
    )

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

    assert get_overall_performance_status(
        alerts
    ) == "CRITICAL"


def test_unlabeled_alerts(
    baseline_metrics,
    unlabeled_batch,
):

    current = calculate_performance_metrics(
        unlabeled_batch.data
    )

    alerts = evaluate_performance_alerts(
        baseline_metrics,
        current,
    )

    assert all(
        alert["status"] == "NOT_AVAILABLE"
        for alert in alerts
    )


@pytest.mark.parametrize(
    "statuses,expected",
    [
        ([], "NOT_AVAILABLE"),
        (["PASS"], "PASS"),
        (["PASS", "PASS"], "PASS"),
        (["PASS", "WARNING"], "WARNING"),
        (["WARNING", "CRITICAL"], "CRITICAL"),
        (["PASS", "NOT_AVAILABLE"], "NOT_AVAILABLE"),
        (["WARNING", "NOT_AVAILABLE"], "WARNING"),
        (["CRITICAL", "NOT_AVAILABLE"], "CRITICAL"),
    ],
)
def test_overall_performance_status(
    statuses,
    expected,
):

    alerts = [
        {"status": status}
        for status in statuses
    ]

    assert get_overall_performance_status(
        alerts
    ) == expected


def test_unknown_alert_status():

    with pytest.raises(ValueError):

        get_overall_performance_status([
            {"status": "UNKNOWN"}
        ])


# ============================================================
# METRIC COMPARISONS
# ============================================================

def test_metric_comparison_count(
    baseline_metrics,
    current_metrics,
):

    comparisons = compare_performance_metrics(
        baseline_metrics,
        current_metrics,
    )

    assert len(comparisons) == 10


def test_metric_comparison_changes(
    baseline_metrics,
    current_metrics,
):

    comparisons = compare_performance_metrics(
        baseline_metrics,
        current_metrics,
    )

    for row in comparisons:

        metric = row["metric"]

        expected = (
            current_metrics[metric]
            - baseline_metrics[metric]
        )

        assert row["change"] == pytest.approx(
            expected
        )


def test_unavailable_metric_comparison(
    baseline_metrics,
    unlabeled_batch,
):

    current = calculate_performance_metrics(
        unlabeled_batch.data
    )

    comparisons = compare_performance_metrics(
        baseline_metrics,
        current,
    )

    assert all(
        row["change"] is None
        for row in comparisons
    )


# ============================================================
# EVIDENTLY CLASSIFICATION REPORTS
# ============================================================

def test_evidently_metric_count(
    evidently_output,
):

    output, _ = evidently_output

    assert len(output["metrics"]) == 14


def test_evidently_verification(
    evidently_output,
):

    output, expected = evidently_output

    verification = verify_evidently_metrics(
        output,
        expected,
    )

    assert len(verification) == 10

    assert all(
        row["verified"] is True
        for row in verification
    )


def test_evidently_verification_error(
    evidently_output,
):

    output, expected = evidently_output

    verification = verify_evidently_metrics(
        output,
        expected,
    )

    assert max(
        row["absolute_error"]
        for row in verification
    ) <= 1e-8


def test_evidently_mapping_coverage(
    evidently_output,
):

    output, expected = evidently_output

    verification = verify_evidently_metrics(
        output,
        expected,
    )

    assert {
        row["evidently_metric"]
        for row in verification
    } == set(EVIDENTLY_METRIC_MAPPING)


def test_missing_evidently_metrics(
    baseline_metrics,
):

    with pytest.raises(ValueError):

        verify_evidently_metrics(
            {},
            baseline_metrics,
        )


def test_missing_required_evidently_metric(
    evidently_output,
):

    output, expected = evidently_output

    output = copy.deepcopy(output)

    output["metrics"] = [
        metric
        for metric in output["metrics"]
        if not metric["config"]["type"].endswith(
            ":Accuracy"
        )
    ]

    with pytest.raises(
        ValueError,
        match="Missing Evidently classification metrics",
    ):

        verify_evidently_metrics(
            output,
            expected,
        )


def test_duplicate_evidently_metric(
    evidently_output,
):

    output, expected = evidently_output

    output = copy.deepcopy(output)

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"]["type"].endswith(
            ":Accuracy"
        )
    )

    output["metrics"].append(
        copy.deepcopy(metric)
    )

    with pytest.raises(
        ValueError,
        match="Duplicate Evidently metric",
    ):

        verify_evidently_metrics(
            output,
            expected,
        )


def test_evidently_metric_disagreement(
    evidently_output,
):

    output, expected = evidently_output

    output = copy.deepcopy(output)

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"]["type"].endswith(
            ":Accuracy"
        )
    )

    metric["value"] += 0.1

    with pytest.raises(
        ValueError,
        match="Evidently and scikit-learn disagree",
    ):

        verify_evidently_metrics(
            output,
            expected,
        )


@pytest.mark.parametrize(
    "value",
    [None, float("nan"), float("inf")],
)
def test_invalid_evidently_metric_value(
    evidently_output,
    value,
):

    output, expected = evidently_output

    output = copy.deepcopy(output)

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"]["type"].endswith(
            ":Accuracy"
        )
    )

    metric["value"] = value

    with pytest.raises(ValueError):

        verify_evidently_metrics(
            output,
            expected,
        )


def test_evidently_unavailable_expected_metric(
    evidently_output,
):

    output, expected = evidently_output

    expected = copy.deepcopy(expected)

    expected["precision"] = None

    verification = verify_evidently_metrics(
        output,
        expected,
    )

    precision = next(
        row
        for row in verification
        if row["evidently_metric"] == "Precision"
    )

    assert precision["verified"] is None

    assert precision["absolute_error"] is None


def test_unlabeled_evidently_report(
    baseline_batch,
    unlabeled_batch,
):

    with pytest.raises(
        ValueError,
        match="Missing current target labels",
    ):

        generate_performance_report(
            baseline_batch.data,
            unlabeled_batch.data,
        )


def test_single_class_evidently_report(
    baseline_batch,
):

    current = baseline_batch.data.loc[
        baseline_batch.data["Churn"].eq(0)
    ]

    with pytest.raises(
        ValueError,
        match="Both target classes required",
    ):

        generate_performance_report(
            baseline_batch.data,
            current,
        )


# ============================================================
# SCENARIO PREDICTION ALIGNMENT
# ============================================================

@pytest.mark.parametrize(
    "scenario,rows",
    [
        ("baseline", 1409),
        ("short_tenure", 419),
        ("month_to_month", 776),
        ("fiber_optic", 640),
        ("high_monthly_charges", 570),
    ],
)
def test_scenario_prediction_selection(
    partitions,
    baseline_batch,
    scenario,
    rows,
):

    raw = select_monitoring_scenario(
        partitions.validation,
        scenario=scenario,
    )

    batch = select_scenario_predictions(
        baseline_batch,
        raw,
        scenario,
    )

    assert len(batch.data) == rows

    assert batch.scenario == scenario

    assert batch.data[
        "customerID"
    ].tolist() == raw["customerID"].tolist()

    assert batch.model_info == (
        baseline_batch.model_info
    )


def test_scenario_probabilities_preserved(
    baseline_batch,
    short_tenure_batch,
):

    reference = baseline_batch.data.set_index(
        "customerID"
    )

    current = short_tenure_batch.data

    expected = reference.loc[
        current["customerID"],
        "churn_probability",
    ].to_numpy()

    np.testing.assert_array_equal(
        current["churn_probability"].to_numpy(),
        expected,
    )


def test_duplicate_scenario_ids(
    partitions,
    baseline_batch,
):

    raw = partitions.validation.head(100).copy()

    raw.iloc[0, raw.columns.get_loc("customerID")] = (
        raw.iloc[1]["customerID"]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate scenario customer IDs",
    ):

        select_scenario_predictions(
            baseline_batch,
            raw,
            "baseline",
        )


def test_missing_scenario_customer(
    partitions,
    baseline_batch,
):

    raw = partitions.validation.head(100).copy()

    raw.iloc[0, raw.columns.get_loc("customerID")] = (
        "unknown-test-customer"
    )

    with pytest.raises(
        ValueError,
        match="missing from baseline predictions",
    ):

        select_scenario_predictions(
            baseline_batch,
            raw,
            "baseline",
        )


def test_scenario_target_mismatch(
    partitions,
    baseline_batch,
):

    raw = partitions.validation.head(100).copy()

    original = raw.iloc[0]["Churn"]

    raw.iloc[0, raw.columns.get_loc("Churn")] = (
        "No" if original == "Yes" else "Yes"
    )

    with pytest.raises(
        ValueError,
        match="Scenario target labels disagree",
    ):

        select_scenario_predictions(
            baseline_batch,
            raw,
            "baseline",
        )


def test_invalid_scenario_selection(
    partitions,
    baseline_batch,
):

    with pytest.raises(ValueError):

        select_scenario_predictions(
            baseline_batch,
            partitions.validation,
            "unknown",
        )


# ============================================================
# SINGLE-SCENARIO REPORT GENERATION
# ============================================================

def test_baseline_performance_report(
    baseline_batch,
    tmp_path,
):

    summary = run_model_performance_monitoring(
        baseline_batch,
        baseline_batch,
        scenario="baseline",
        reports_dir=tmp_path,
    )

    assert summary["overall_status"] == "PASS"

    assert summary[
        "evidently_report_generated"
    ] is True

    assert summary["evidently_metric_count"] == 14

    assert summary[
        "evidently_verified_metric_count"
    ] == 10

    assert summary[
        "baseline_partition"
    ] == "validation"

    assert len(
        list((tmp_path / "baseline").glob("*"))
    ) == 6


def test_unlabeled_performance_report(
    baseline_batch,
    unlabeled_batch,
    tmp_path,
):

    summary = run_model_performance_monitoring(
        baseline_batch,
        unlabeled_batch,
        reports_dir=tmp_path,
    )

    assert summary[
        "overall_status"
    ] == "NOT_AVAILABLE"

    assert summary[
        "evidently_report_generated"
    ] is False

    assert summary[
        "evidently_skip_reason"
    ] is not None

    assert len(
        list((tmp_path / "baseline").glob("*"))
    ) == 3


def test_single_class_performance_report(
    baseline_batch,
    tmp_path,
):

    current = MonitoringBatch(
        data=baseline_batch.data.loc[
            baseline_batch.data["Churn"].eq(0)
        ].copy(),
        model_info=baseline_batch.model_info.copy(),
        scenario="baseline",
        labels_available=True,
    )

    summary = run_model_performance_monitoring(
        baseline_batch,
        current,
        reports_dir=tmp_path,
    )

    assert summary[
        "evidently_report_generated"
    ] is False

    assert summary["current_metrics"][
        "roc_auc"
    ] is None


def test_stale_evidently_reports_removed(
    baseline_batch,
    unlabeled_batch,
    tmp_path,
):

    directory = tmp_path / "baseline"

    directory.mkdir()

    stale_files = [
        "performance_report.html",
        "performance_report.json",
        "evidently_metric_verification.csv",
    ]

    for filename in stale_files:

        (directory / filename).write_text(
            "stale",
            encoding="utf-8",
        )

    run_model_performance_monitoring(
        baseline_batch,
        unlabeled_batch,
        reports_dir=tmp_path,
    )

    for filename in stale_files:

        assert not (directory / filename).exists()


def test_performance_model_mismatch(
    baseline_batch,
    short_tenure_batch,
    tmp_path,
):

    short_tenure_batch.model_info[
        "model_version"
    ] = "3"

    with pytest.raises(
        ValueError,
        match="model metadata disagree",
    ):

        run_model_performance_monitoring(
            baseline_batch,
            short_tenure_batch,
            scenario="short_tenure",
            reports_dir=tmp_path,
        )


def test_invalid_report_scenario(
    baseline_batch,
    tmp_path,
):

    with pytest.raises(ValueError):

        run_model_performance_monitoring(
            baseline_batch,
            baseline_batch,
            scenario="unknown",
            reports_dir=tmp_path,
        )


# ============================================================
# MULTI-SCENARIO INTEGRATION TESTS
# ============================================================

@pytest.fixture(scope="module")
def all_performance_reports(
    partitions,
    tmp_path_factory,
):

    directory = tmp_path_factory.mktemp(
        "performance_monitoring"
    )

    model_info = make_model_info()

    calls = []

    def mock_get_model_info(client):

        return copy.deepcopy(model_info)

    def mock_collect_predictions(
        raw,
        client,
        model_info,
        scenario,
        config=DEFAULT_MONITORING_CONFIG,
    ):

        calls.append({
            "scenario": scenario,
            "rows": len(raw),
        })

        return make_mock_batch(
            raw,
            scenario=scenario,
            model_info=model_info,
        )

    with pytest.MonkeyPatch.context() as patch:

        patch.setattr(
            "src.model_performance_monitoring.get_active_model_info",
            mock_get_model_info,
        )

        patch.setattr(
            "src.model_performance_monitoring.collect_monitoring_predictions",
            mock_collect_predictions,
        )

        comparison, alerts = (
            run_all_performance_scenarios(
                reports_dir=directory,
                client=object(),
            )
        )

    return directory, comparison, alerts, calls


def test_all_scenario_count(
    all_performance_reports,
):

    _, comparison, _, _ = all_performance_reports

    assert len(comparison) == 5


def test_all_scenario_order(
    all_performance_reports,
):

    _, comparison, _, _ = all_performance_reports

    assert comparison[
        "scenario"
    ].tolist() == list(SUPPORTED_SCENARIOS)


def test_baseline_predictions_reused(
    all_performance_reports,
):

    _, _, _, calls = all_performance_reports

    assert calls == [
        {
            "scenario": "baseline",
            "rows": 1409,
        }
    ]


def test_total_alert_evaluations(
    all_performance_reports,
):

    _, _, alerts, _ = all_performance_reports

    assert len(alerts) == 20


def test_unique_alert_evaluations(
    all_performance_reports,
):

    _, _, alerts, _ = all_performance_reports

    assert not alerts.duplicated(
        subset=["scenario", "metric"]
    ).any()


def test_all_performance_metrics(
    all_performance_reports,
):

    _, comparison, _, _ = all_performance_reports

    assert comparison[
        list(PERFORMANCE_METRICS)
    ].notna().all().all()


def test_all_confusion_matrices(
    all_performance_reports,
):

    _, comparison, _, _ = all_performance_reports

    totals = comparison[
        list(CONFUSION_MATRIX_FIELDS)
    ].sum(axis=1)

    assert totals.eq(
        comparison["current_rows"]
    ).all()


def test_all_evidently_verifications(
    all_performance_reports,
):

    _, comparison, _, _ = all_performance_reports

    assert comparison[
        "evidently_verified_metrics"
    ].eq(10).all()


def test_baseline_overall_status(
    all_performance_reports,
):

    _, comparison, _, _ = all_performance_reports

    baseline = comparison.loc[
        comparison["scenario"].eq("baseline")
    ].iloc[0]

    assert baseline["overall_status"] == "PASS"


# ============================================================
# REPORT EXPORT VERIFICATION
# ============================================================

def test_total_report_files(
    all_performance_reports,
):

    directory, _, _, _ = all_performance_reports

    files = [
        path
        for path in directory.rglob("*")
        if path.is_file()
    ]

    assert len(files) == 34


@pytest.mark.parametrize(
    "scenario",
    SUPPORTED_SCENARIOS,
)
def test_scenario_report_files(
    all_performance_reports,
    scenario,
):

    directory, _, _, _ = all_performance_reports

    filenames = [
        "performance_report.html",
        "performance_report.json",
        "performance_metrics.csv",
        "performance_alerts.csv",
        "performance_summary.json",
        "evidently_metric_verification.csv",
    ]

    for filename in filenames:

        path = directory / scenario / filename

        assert path.exists()

        assert path.stat().st_size > 0


def test_performance_comparison_csv(
    all_performance_reports,
):

    directory, comparison, _, _ = (
        all_performance_reports
    )

    exported = pd.read_csv(
        directory / "performance_scenario_comparison.csv"
    )

    pd.testing.assert_frame_equal(
        exported,
        comparison,
        check_dtype=False,
    )


def test_performance_alert_csv(
    all_performance_reports,
):

    directory, _, alerts, _ = (
        all_performance_reports
    )

    exported = pd.read_csv(
        directory / "all_performance_alerts.csv"
    )

    pd.testing.assert_frame_equal(
        exported,
        alerts,
        check_dtype=False,
    )


def test_all_metric_comparison_csv(
    all_performance_reports,
):

    directory, _, _, _ = all_performance_reports

    exported = pd.read_csv(
        directory
        / "all_performance_metric_comparisons.csv"
    )

    assert len(exported) == 50

    assert not exported.duplicated(
        subset=["scenario", "metric"]
    ).any()


def test_performance_monitoring_summary(
    all_performance_reports,
    partitions,
):

    directory, _, _, _ = all_performance_reports

    summary = json.loads(
        (
            directory
            / "performance_monitoring_summary.json"
        ).read_text(encoding="utf-8")
    )

    assert summary["scenario_count"] == 5

    assert summary["dataset_sha256"] == (
        partitions.dataset_sha256
    )

    assert summary["baseline_partition"] == "validation"

    assert summary["monitoring_mode"] == (
        "simulated_batch_monitoring"
    )

    assert summary["model_info"][
        "model_version"
    ] == "2"


@pytest.mark.parametrize(
    "scenario",
    SUPPORTED_SCENARIOS,
)
def test_scenario_dataset_fingerprint(
    all_performance_reports,
    partitions,
    scenario,
):

    directory, _, _, _ = all_performance_reports

    summary = json.loads(
        (
            directory
            / scenario
            / "performance_summary.json"
        ).read_text(encoding="utf-8")
    )

    assert summary["dataset_sha256"] == (
        partitions.dataset_sha256
    )

    assert summary["comparison_type"] == (
        "overlapping_population_comparison"
    )
