
"""Tests for Evidently feature drift monitoring."""

import copy
import json
from dataclasses import replace

import pandas as pd
import pytest

from src.monitoring_config import (
    DEFAULT_MONITORING_CONFIG,
    MONITORING_FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)

from src.monitoring_data import (
    SUPPORTED_SCENARIOS,
    load_monitoring_partitions,
    select_monitoring_scenario,
)

from src.drift_monitoring import (
    DRIFT_COUNT_METRIC,
    VALUE_DRIFT_METRIC,
    calculate_drift_status,
    validate_metric_number,
    determine_feature_drift,
    generate_feature_drift_report,
    extract_feature_drift_details,
    extract_aggregate_drift,
    summarize_feature_drift,
    run_feature_drift_monitoring,
    run_all_drift_scenarios,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def partitions():

    return load_monitoring_partitions()


@pytest.fixture(scope="module")
def baseline_output(partitions):

    result = generate_feature_drift_report(
        partitions.reference,
        partitions.validation,
    )

    return result.dict()


@pytest.fixture(scope="module")
def short_tenure_output(partitions):

    current = select_monitoring_scenario(
        partitions.validation,
        scenario="short_tenure",
    )

    result = generate_feature_drift_report(
        partitions.reference,
        current,
    )

    return result.dict()


@pytest.fixture
def baseline_metrics(baseline_output):

    return copy.deepcopy(
        baseline_output
    )


@pytest.fixture(scope="module")
def all_scenario_reports(tmp_path_factory):

    directory = tmp_path_factory.mktemp(
        "feature_drift"
    )

    comparison, details = (
        run_all_drift_scenarios(
            reports_dir=directory,
        )
    )

    return directory, comparison, details


# ============================================================
# DRIFT STATUS TESTS
# ============================================================

@pytest.mark.parametrize(
    "share,expected",
    [
        (0.0, "PASS"),
        (0.10, "PASS"),
        (0.2999, "PASS"),
        (0.30, "WARNING"),
        (0.40, "WARNING"),
        (0.4999, "WARNING"),
        (0.50, "CRITICAL"),
        (0.75, "CRITICAL"),
        (1.0, "CRITICAL"),
    ],
)
def test_drift_status(share, expected):

    assert calculate_drift_status(
        share
    ) == expected


@pytest.mark.parametrize(
    "share",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.5",
        None,
    ],
)
def test_invalid_drift_share(share):

    with pytest.raises(ValueError):

        calculate_drift_status(share)


def test_custom_drift_thresholds():

    config = replace(
        DEFAULT_MONITORING_CONFIG,
        drift_warning=0.20,
        drift_critical=0.40,
    )

    assert calculate_drift_status(
        0.19,
        config=config,
    ) == "PASS"

    assert calculate_drift_status(
        0.20,
        config=config,
    ) == "WARNING"

    assert calculate_drift_status(
        0.40,
        config=config,
    ) == "CRITICAL"


# ============================================================
# METRIC VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        "0.1",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_metric_number(value):

    with pytest.raises(ValueError):

        validate_metric_number(
            value,
            "test_metric",
        )


def test_valid_metric_number():

    assert validate_metric_number(
        0.25,
        "test_metric",
    ) == 0.25


@pytest.mark.parametrize(
    "method",
    [
        "wasserstein",
        "jensenshannon",
        "Wasserstein distance (normed)",
        "Jensen-Shannon distance",
    ],
)
@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, False),
        (0.0999, False),
        (0.1, True),
        (0.25, True),
    ],
)
def test_distance_drift_decision(
    method,
    score,
    expected,
):

    assert determine_feature_drift(
        score=score,
        threshold=0.1,
        method=method,
    ) is expected


def test_unsupported_method():

    with pytest.raises(
        ValueError,
        match="Unsupported drift method",
    ):

        determine_feature_drift(
            score=0.2,
            threshold=0.1,
            method="unknown",
        )


def test_negative_drift_score():

    with pytest.raises(ValueError):

        determine_feature_drift(
            score=-0.1,
            threshold=0.1,
            method="wasserstein",
        )


@pytest.mark.parametrize(
    "threshold",
    [0.0, -0.1],
)
def test_invalid_distance_threshold(threshold):

    with pytest.raises(ValueError):

        determine_feature_drift(
            score=0.2,
            threshold=threshold,
            method="wasserstein",
        )


# ============================================================
# EVIDENTLY OUTPUT TESTS
# ============================================================

def test_baseline_metric_count(baseline_output):

    assert len(
        baseline_output["metrics"]
    ) == 24


def test_short_tenure_metric_count(
    short_tenure_output,
):

    assert len(
        short_tenure_output["metrics"]
    ) == 24


def test_feature_metric_count(baseline_output):

    metrics = [
        metric
        for metric in baseline_output["metrics"]
        if metric["config"]["type"]
        == VALUE_DRIFT_METRIC
    ]

    assert len(metrics) == 23


def test_aggregate_metric_count(baseline_output):

    metrics = [
        metric
        for metric in baseline_output["metrics"]
        if metric["config"]["type"]
        == DRIFT_COUNT_METRIC
    ]

    assert len(metrics) == 1


# ============================================================
# FEATURE METRIC PARSING
# ============================================================

def test_feature_details_count(baseline_output):

    details = extract_feature_drift_details(
        baseline_output
    )

    assert len(details) == 23


def test_feature_details_order(baseline_output):

    details = extract_feature_drift_details(
        baseline_output
    )

    assert details["feature"].tolist() == list(
        MONITORING_FEATURES
    )


def test_feature_details_unique(baseline_output):

    details = extract_feature_drift_details(
        baseline_output
    )

    assert details["feature"].is_unique


def test_numerical_feature_types(baseline_output):

    details = extract_feature_drift_details(
        baseline_output
    )

    numerical = details.loc[
        details["feature_type"].eq("numerical"),
        "feature",
    ]

    assert set(numerical) == set(
        NUMERICAL_FEATURES
    )


def test_categorical_feature_types(
    baseline_output,
):

    details = extract_feature_drift_details(
        baseline_output
    )

    categorical = details.loc[
        details["feature_type"].eq("categorical"),
        "feature",
    ]

    assert set(categorical) == set(
        CATEGORICAL_FEATURES
    )


def test_baseline_has_no_drift(baseline_output):

    details = extract_feature_drift_details(
        baseline_output
    )

    assert not details[
        "drift_detected"
    ].any()

    assert details[
        "status"
    ].eq("STABLE").all()


def test_short_tenure_drift_count(
    short_tenure_output,
):

    details = extract_feature_drift_details(
        short_tenure_output
    )

    assert details[
        "drift_detected"
    ].sum() == 16


def test_short_tenure_feature_drift(
    short_tenure_output,
):

    details = extract_feature_drift_details(
        short_tenure_output
    )

    tenure = details.loc[
        details["feature"].eq("tenure")
    ].iloc[0]

    assert bool(
        tenure["drift_detected"]
    )

    assert (
        tenure["drift_score"]
        >= tenure["drift_threshold"]
    )


def test_missing_metrics_rejected():

    with pytest.raises(ValueError):

        extract_feature_drift_details({})


def test_missing_feature_metric(
    baseline_metrics,
):

    baseline_metrics["metrics"] = [
        metric
        for metric in baseline_metrics["metrics"]
        if metric["config"].get("column")
        != "tenure"
    ]

    with pytest.raises(
        ValueError,
        match="Missing feature drift metrics",
    ):

        extract_feature_drift_details(
            baseline_metrics
        )


def test_duplicate_feature_metric(
    baseline_metrics,
):

    metric = next(
        metric
        for metric in baseline_metrics["metrics"]
        if metric["config"].get("column")
        == "tenure"
    )

    baseline_metrics["metrics"].append(
        copy.deepcopy(metric)
    )

    with pytest.raises(
        ValueError,
        match="Duplicate drift metric",
    ):

        extract_feature_drift_details(
            baseline_metrics
        )


def test_unexpected_feature_metric(
    baseline_metrics,
):

    metric = next(
        metric
        for metric in baseline_metrics["metrics"]
        if metric["config"].get("column")
        == "tenure"
    )

    metric["config"]["column"] = "unknown"

    with pytest.raises(
        ValueError,
        match="Unexpected monitoring feature",
    ):

        extract_feature_drift_details(
            baseline_metrics
        )


def test_nonfinite_feature_score(
    baseline_metrics,
):

    metric = next(
        metric
        for metric in baseline_metrics["metrics"]
        if metric["config"].get("column")
        == "tenure"
    )

    metric["value"] = float("nan")

    with pytest.raises(ValueError):

        extract_feature_drift_details(
            baseline_metrics
        )


# ============================================================
# AGGREGATE METRIC PARSING
# ============================================================

def test_baseline_aggregate(baseline_output):

    aggregate = extract_aggregate_drift(
        baseline_output
    )

    assert aggregate[
        "drifted_feature_count"
    ] == 0

    assert aggregate[
        "drifted_feature_share"
    ] == 0.0


def test_short_tenure_aggregate(
    short_tenure_output,
):

    aggregate = extract_aggregate_drift(
        short_tenure_output
    )

    assert aggregate[
        "drifted_feature_count"
    ] == 16

    assert aggregate[
        "drifted_feature_share"
    ] == pytest.approx(16 / 23)


def test_missing_aggregate_metric(
    baseline_metrics,
):

    baseline_metrics["metrics"] = [
        metric
        for metric in baseline_metrics["metrics"]
        if metric["config"]["type"]
        != DRIFT_COUNT_METRIC
    ]

    with pytest.raises(ValueError):

        extract_aggregate_drift(
            baseline_metrics
        )


def test_duplicate_aggregate_metric(
    baseline_metrics,
):

    metric = next(
        metric
        for metric in baseline_metrics["metrics"]
        if metric["config"]["type"]
        == DRIFT_COUNT_METRIC
    )

    baseline_metrics["metrics"].append(
        copy.deepcopy(metric)
    )

    with pytest.raises(ValueError):

        extract_aggregate_drift(
            baseline_metrics
        )


@pytest.mark.parametrize(
    "count",
    [-1, 24, 1.5, float("nan")],
)
def test_invalid_aggregate_count(
    baseline_metrics,
    count,
):

    metric = next(
        metric
        for metric in baseline_metrics["metrics"]
        if metric["config"]["type"]
        == DRIFT_COUNT_METRIC
    )

    metric["value"]["count"] = count

    with pytest.raises(ValueError):

        extract_aggregate_drift(
            baseline_metrics
        )


def test_aggregate_count_share_mismatch(
    baseline_metrics,
):

    metric = next(
        metric
        for metric in baseline_metrics["metrics"]
        if metric["config"]["type"]
        == DRIFT_COUNT_METRIC
    )

    metric["value"]["share"] = 0.5

    with pytest.raises(
        ValueError,
        match="count and share disagree",
    ):

        extract_aggregate_drift(
            baseline_metrics
        )


# ============================================================
# DRIFT SUMMARY
# ============================================================

def test_baseline_summary(baseline_output):

    details = extract_feature_drift_details(
        baseline_output
    )

    aggregate = extract_aggregate_drift(
        baseline_output
    )

    summary = summarize_feature_drift(
        details=details,
        aggregate=aggregate,
        scenario="baseline",
        reference_rows=4225,
        current_rows=1409,
    )

    assert summary["status"] == "PASS"
    assert summary["total_features"] == 23
    assert summary["stable_feature_count"] == 23
    assert summary["drifted_feature_count"] == 0


def test_short_tenure_summary(
    short_tenure_output,
):

    details = extract_feature_drift_details(
        short_tenure_output
    )

    aggregate = extract_aggregate_drift(
        short_tenure_output
    )

    summary = summarize_feature_drift(
        details=details,
        aggregate=aggregate,
        scenario="short_tenure",
        reference_rows=4225,
        current_rows=419,
    )

    assert summary["status"] == "CRITICAL"

    assert summary[
        "drifted_feature_count"
    ] == 16

    assert summary[
        "stable_feature_count"
    ] == 7

    assert summary[
        "drifted_feature_percentage"
    ] == pytest.approx(
        16 / 23 * 100
    )


def test_summary_aggregate_mismatch(
    baseline_output,
):

    details = extract_feature_drift_details(
        baseline_output
    )

    aggregate = extract_aggregate_drift(
        baseline_output
    )

    aggregate["drifted_feature_count"] = 1

    with pytest.raises(
        ValueError,
        match="drift counts disagree",
    ):

        summarize_feature_drift(
            details=details,
            aggregate=aggregate,
            scenario="baseline",
            reference_rows=4225,
            current_rows=1409,
        )


def test_summary_feature_count_mismatch(
    baseline_output,
):

    details = extract_feature_drift_details(
        baseline_output
    ).head(22)

    aggregate = extract_aggregate_drift(
        baseline_output
    )

    with pytest.raises(ValueError):

        summarize_feature_drift(
            details=details,
            aggregate=aggregate,
            scenario="baseline",
            reference_rows=4225,
            current_rows=1409,
        )


# ============================================================
# RAW DATA VALIDATION
# ============================================================

def test_invalid_current_rejected(partitions):

    current = (
        partitions.validation
        .head(100)
        .reset_index(drop=True)
        .copy()
    )

    current.loc[0, "Contract"] = "Invalid"

    with pytest.raises(
        ValueError,
        match="Invalid current monitoring records",
    ):

        generate_feature_drift_report(
            partitions.reference,
            current,
        )


def test_invalid_reference_rejected(partitions):

    reference = (
        partitions.reference
        .head(100)
        .reset_index(drop=True)
        .copy()
    )

    reference.loc[0, "Contract"] = "Invalid"

    with pytest.raises(
        ValueError,
        match="Invalid reference monitoring records",
    ):

        generate_feature_drift_report(
            reference,
            partitions.validation,
        )


def test_insufficient_current_rows(partitions):

    with pytest.raises(ValueError):

        generate_feature_drift_report(
            partitions.reference,
            partitions.validation.head(10),
        )


def test_unknown_scenario_rejected(
    partitions,
    tmp_path,
):

    with pytest.raises(
        ValueError,
        match="Unsupported monitoring scenario",
    ):

        run_feature_drift_monitoring(
            partitions.reference,
            partitions.validation,
            scenario="unknown",
            reports_dir=tmp_path,
        )


# ============================================================
# MULTI-SCENARIO INTEGRATION TESTS
# ============================================================

def test_all_scenario_count(all_scenario_reports):

    _, comparison, _ = all_scenario_reports

    assert len(comparison) == 5


def test_all_scenario_names(all_scenario_reports):

    _, comparison, _ = all_scenario_reports

    assert comparison[
        "scenario"
    ].tolist() == list(SUPPORTED_SCENARIOS)


def test_total_feature_evaluations(
    all_scenario_reports,
):

    _, _, details = all_scenario_reports

    assert len(details) == 115


@pytest.mark.parametrize(
    "scenario,rows,drift_count,status",
    [
        ("baseline", 1409, 0, "PASS"),
        ("short_tenure", 419, 16, "CRITICAL"),
        ("month_to_month", 776, 10, "WARNING"),
        ("fiber_optic", 640, 13, "CRITICAL"),
        ("high_monthly_charges", 570, 15, "CRITICAL"),
    ],
)
def test_scenario_results(
    all_scenario_reports,
    scenario,
    rows,
    drift_count,
    status,
):

    _, comparison, _ = all_scenario_reports

    result = comparison.loc[
        comparison["scenario"].eq(scenario)
    ].iloc[0]

    assert result["current_rows"] == rows

    assert result[
        "drifted_features"
    ] == drift_count

    assert result["status"] == status


def test_scenario_feature_counts(
    all_scenario_reports,
):

    _, comparison, _ = all_scenario_reports

    assert (
        comparison["drifted_features"]
        + comparison["stable_features"]
    ).eq(23).all()


def test_feature_type_counts(
    all_scenario_reports,
):

    _, comparison, _ = all_scenario_reports

    assert (
        comparison["numerical_drift_count"]
        + comparison["categorical_drift_count"]
    ).eq(
        comparison["drifted_features"]
    ).all()


def test_drift_percentage_consistency(
    all_scenario_reports,
):

    _, comparison, _ = all_scenario_reports

    for _, row in comparison.iterrows():

        assert row[
            "drift_percentage"
        ] == pytest.approx(
            row["drifted_features"] / 23 * 100
        )


def test_no_duplicate_scenario_features(
    all_scenario_reports,
):

    _, _, details = all_scenario_reports

    assert not details.duplicated(
        subset=["scenario", "feature"]
    ).any()


# ============================================================
# REPORT EXPORT TESTS
# ============================================================

def test_total_report_files(
    all_scenario_reports,
):

    directory, _, _ = all_scenario_reports

    files = [
        path
        for path in directory.rglob("*")
        if path.is_file()
    ]

    assert len(files) == 23


@pytest.mark.parametrize(
    "scenario",
    SUPPORTED_SCENARIOS,
)
def test_scenario_report_files(
    all_scenario_reports,
    scenario,
):

    directory, _, _ = all_scenario_reports

    expected_files = [
        "feature_drift_report.html",
        "feature_drift_report.json",
        "feature_drift_details.csv",
        "feature_drift_summary.json",
    ]

    for filename in expected_files:

        path = directory / scenario / filename

        assert path.exists()
        assert path.stat().st_size > 0


def test_comparison_csv_export(
    all_scenario_reports,
):

    directory, comparison, _ = (
        all_scenario_reports
    )

    exported = pd.read_csv(
        directory / "scenario_comparison.csv"
    )

    pd.testing.assert_frame_equal(
        exported,
        comparison,
        check_dtype=False,
    )


def test_combined_details_csv(
    all_scenario_reports,
):

    directory, _, details = all_scenario_reports

    exported = pd.read_csv(
        directory / "all_feature_drift_details.csv"
    )

    assert len(exported) == len(details)

    assert exported["feature"].tolist() == (
        details["feature"].tolist()
    )


def test_monitoring_summary_export(
    all_scenario_reports,
    partitions,
):

    directory, _, _ = all_scenario_reports

    summary = json.loads(
        (
            directory
            / "drift_monitoring_summary.json"
        ).read_text(encoding="utf-8")
    )

    assert summary["scenario_count"] == 5

    assert summary["dataset_sha256"] == (
        partitions.dataset_sha256
    )

    assert summary["monitoring_mode"] == (
        "simulated_batch_monitoring"
    )


@pytest.mark.parametrize(
    "scenario",
    SUPPORTED_SCENARIOS,
)
def test_scenario_dataset_fingerprint(
    all_scenario_reports,
    partitions,
    scenario,
):

    directory, _, _ = all_scenario_reports

    summary = json.loads(
        (
            directory
            / scenario
            / "feature_drift_summary.json"
        ).read_text(encoding="utf-8")
    )

    assert summary["dataset_sha256"] == (
        partitions.dataset_sha256
    )
