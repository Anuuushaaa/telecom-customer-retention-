
"""Tests for prediction and target drift monitoring."""

import copy
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.monitoring_config import (
    DEFAULT_MONITORING_CONFIG,
)

from src.monitoring_data import (
    MonitoringBatch,
    SUPPORTED_SCENARIOS,
    load_monitoring_partitions,
    select_monitoring_scenario,
)

from src.drift_monitoring import (
    DRIFT_COUNT_METRIC,
    VALUE_DRIFT_METRIC,
)

from src.prediction_drift_monitoring import (
    PROBABILITY_COLUMNS,
    PREDICTION_DRIFT_COLUMNS,
    TARGET_COLUMN,
    validate_prediction_data,
    validate_model_consistency,
    calculate_prediction_statistics,
    generate_prediction_drift_report,
    extract_prediction_drift_details,
    summarize_prediction_drift,
    run_prediction_drift_monitoring,
    run_all_prediction_drift_scenarios,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def partitions():

    return load_monitoring_partitions()


@pytest.fixture
def model_info():

    return {
        "registered_model_name": "telecom-churn-classifier",
        "model_alias": "champion",
        "model_version": "2",
        "model_name": "xgboost",
        "calibration_method": "sigmoid",
        "classification_threshold": 0.5,
        "run_id": "mock-monitoring-run",
        "max_batch_size": 1000,
    }


def make_mock_batch(
    raw,
    model_info,
    scenario,
    labels_available=True,
):

    """
    Build deterministic mock predictions using original
    customer records.

    These probabilities are test fixtures, not actual
    registered model predictions.
    """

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
        "customerID": (
            raw["customerID"].to_numpy()
        ),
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
def reference_batch(
    partitions,
    model_info,
):

    return make_mock_batch(
        partitions.reference,
        model_info,
        "training_reference",
    )


@pytest.fixture
def current_batch(
    partitions,
    model_info,
):

    return make_mock_batch(
        partitions.validation,
        model_info,
        "baseline",
    )


@pytest.fixture
def short_tenure_batch(
    partitions,
    model_info,
):

    raw = select_monitoring_scenario(
        partitions.validation,
        scenario="short_tenure",
    )

    return make_mock_batch(
        raw,
        model_info,
        "short_tenure",
    )


@pytest.fixture
def unlabeled_batch(current_batch):

    return MonitoringBatch(
        data=current_batch.data.drop(
            columns=["Churn"]
        ),
        model_info=current_batch.model_info,
        scenario="baseline",
        labels_available=False,
    )


@pytest.fixture(scope="module")
def stable_output(partitions):

    raw = partitions.validation.head(200)

    probabilities = np.linspace(
        0.05,
        0.95,
        len(raw),
    )

    data = pd.DataFrame({
        "customerID": raw["customerID"].to_numpy(),
        "raw_churn_probability": probabilities,
        "churn_probability": probabilities,
        "prediction": (
            probabilities >= 0.5
        ).astype(int),
        "Churn": (
            raw["Churn"]
            .map({"Yes": 1, "No": 0})
            .to_numpy()
        ),
    })

    result, columns = (
        generate_prediction_drift_report(
            data,
            data.copy(),
        )
    )

    return result.dict(), columns


@pytest.fixture
def stable_metrics(stable_output):

    output, columns = stable_output

    return copy.deepcopy(output), list(columns)


# ============================================================
# PREDICTION DATA VALIDATION
# ============================================================

def test_valid_prediction_data(current_batch):

    validated = validate_prediction_data(
        current_batch.data
    )

    assert len(validated) == 1409

    assert validated[
        "customerID"
    ].is_unique


def test_validation_does_not_modify_input(
    current_batch,
):

    original = current_batch.data.copy(
        deep=True
    )

    validate_prediction_data(
        current_batch.data
    )

    pd.testing.assert_frame_equal(
        current_batch.data,
        original,
    )


def test_unlabeled_data_is_valid(
    unlabeled_batch,
):

    validated = validate_prediction_data(
        unlabeled_batch.data
    )

    assert TARGET_COLUMN not in validated


def test_non_dataframe_rejected():

    with pytest.raises(TypeError):

        validate_prediction_data([])


def test_empty_dataframe_rejected(
    current_batch,
):

    with pytest.raises(ValueError):

        validate_prediction_data(
            current_batch.data.head(0)
        )


def test_insufficient_rows_rejected(
    current_batch,
):

    with pytest.raises(
        ValueError,
        match="Insufficient monitoring records",
    ):

        validate_prediction_data(
            current_batch.data.head(99)
        )


@pytest.mark.parametrize(
    "column",
    [
        "customerID",
        "raw_churn_probability",
        "churn_probability",
        "prediction",
    ],
)
def test_missing_required_columns(
    current_batch,
    column,
):

    data = current_batch.data.drop(
        columns=[column]
    )

    with pytest.raises(
        ValueError,
        match="Missing columns",
    ):

        validate_prediction_data(data)


def test_duplicate_columns_rejected(
    current_batch,
):

    data = pd.concat(
        [
            current_batch.data,
            current_batch.data[["prediction"]],
        ],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate monitoring columns",
    ):

        validate_prediction_data(data)


@pytest.mark.parametrize(
    "customer_id",
    ["", " ", None],
)
def test_invalid_customer_ids(
    current_batch,
    customer_id,
):

    data = current_batch.data.copy()

    data.loc[0, "customerID"] = customer_id

    with pytest.raises(
        ValueError,
        match="Invalid or duplicate customer IDs",
    ):

        validate_prediction_data(data)


def test_duplicate_customer_ids(
    current_batch,
):

    data = current_batch.data.copy()

    data.loc[0, "customerID"] = (
        data.loc[1, "customerID"]
    )

    with pytest.raises(ValueError):

        validate_prediction_data(data)


@pytest.mark.parametrize(
    "column",
    PROBABILITY_COLUMNS,
)
@pytest.mark.parametrize(
    "value",
    [
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_probabilities(
    current_batch,
    column,
    value,
):

    data = current_batch.data.copy()

    data.loc[0, column] = value

    with pytest.raises(
        ValueError,
        match="Invalid probabilities",
    ):

        validate_prediction_data(data)


@pytest.mark.parametrize(
    "column",
    ["prediction", "Churn"],
)
@pytest.mark.parametrize(
    "value",
    [-1, 2, 0.5, float("nan")],
)
def test_invalid_binary_labels(
    current_batch,
    column,
    value,
):

    data = current_batch.data.copy()

    data[column] = data[column].astype(float)

    data.loc[0, column] = value

    with pytest.raises(
        ValueError,
        match="Invalid binary labels",
    ):

        validate_prediction_data(data)


def test_probability_boundaries(
    current_batch,
):

    data = current_batch.data.copy()

    data.loc[0, "churn_probability"] = 0.0

    data.loc[1, "churn_probability"] = 1.0

    validated = validate_prediction_data(data)

    assert validated.loc[
        0, "churn_probability"
    ] == 0.0

    assert validated.loc[
        1, "churn_probability"
    ] == 1.0


# ============================================================
# MODEL CONSISTENCY
# ============================================================

def test_matching_model_metadata(
    reference_batch,
    current_batch,
):

    metadata = validate_model_consistency(
        reference_batch,
        current_batch,
    )

    assert metadata == reference_batch.model_info


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_version", "3"),
        ("model_name", "logistic_regression"),
        ("calibration_method", "isotonic"),
        ("classification_threshold", 0.8),
        ("run_id", "different-run"),
        ("model_alias", "challenger"),
    ],
)
def test_model_metadata_mismatch(
    reference_batch,
    current_batch,
    field,
    value,
):

    current_batch.model_info[field] = value

    with pytest.raises(
        ValueError,
        match="model metadata disagree",
    ):

        validate_model_consistency(
            reference_batch,
            current_batch,
        )


@pytest.mark.parametrize(
    "field",
    [
        "model_version",
        "model_name",
        "run_id",
        "classification_threshold",
        "calibration_method",
    ],
)
def test_missing_model_metadata(
    reference_batch,
    current_batch,
    field,
):

    reference_batch.model_info.pop(field)

    current_batch.model_info.pop(field)

    with pytest.raises(
        ValueError,
        match="Missing model metadata",
    ):

        validate_model_consistency(
            reference_batch,
            current_batch,
        )


def test_prediction_threshold_mismatch(
    reference_batch,
    current_batch,
):

    current_batch.data.loc[0, "prediction"] = (
        1 - current_batch.data.loc[0, "prediction"]
    )

    with pytest.raises(
        ValueError,
        match="Predictions disagree",
    ):

        validate_model_consistency(
            reference_batch,
            current_batch,
        )


@pytest.mark.parametrize(
    "column",
    [
        "model_name",
        "model_version",
        "model_run_id",
        "calibration_method",
    ],
)
def test_row_metadata_mismatch(
    reference_batch,
    current_batch,
    column,
):

    current_batch.data[column] = (
        current_batch.data[column].astype(str)
    )

    current_batch.data.loc[0, column] = "invalid"

    with pytest.raises(
        ValueError,
        match="Inconsistent prediction metadata",
    ):

        validate_model_consistency(
            reference_batch,
            current_batch,
        )


@pytest.mark.parametrize(
    "column",
    [
        "model_name",
        "model_version",
        "model_run_id",
        "calibration_method",
    ],
)
def test_missing_row_metadata(
    reference_batch,
    current_batch,
    column,
):

    current_batch.data.drop(
        columns=[column],
        inplace=True,
    )

    with pytest.raises(
        ValueError,
        match="Missing prediction metadata",
    ):

        validate_model_consistency(
            reference_batch,
            current_batch,
        )


def test_row_threshold_mismatch(
    reference_batch,
    current_batch,
):

    current_batch.data.loc[
        0, "classification_threshold"
    ] = 0.8

    with pytest.raises(
        ValueError,
        match="Inconsistent classification thresholds",
    ):

        validate_model_consistency(
            reference_batch,
            current_batch,
        )


def test_missing_row_threshold(
    reference_batch,
    current_batch,
):

    current_batch.data.drop(
        columns=["classification_threshold"],
        inplace=True,
    )

    with pytest.raises(
        ValueError,
        match="Missing prediction threshold",
    ):

        validate_model_consistency(
            reference_batch,
            current_batch,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("inf"), True],
)
def test_invalid_model_threshold(
    reference_batch,
    current_batch,
    threshold,
):

    reference_batch.model_info[
        "classification_threshold"
    ] = threshold

    current_batch.model_info[
        "classification_threshold"
    ] = threshold

    with pytest.raises(ValueError):

        validate_model_consistency(
            reference_batch,
            current_batch,
        )


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def test_prediction_statistics(
    current_batch,
):

    data = current_batch.data

    statistics = calculate_prediction_statistics(
        data
    )

    assert statistics["total_rows"] == len(data)

    assert statistics[
        "mean_churn_probability"
    ] == pytest.approx(
        data["churn_probability"].mean()
    )

    assert statistics[
        "median_churn_probability"
    ] == pytest.approx(
        data["churn_probability"].median()
    )

    assert statistics[
        "mean_raw_churn_probability"
    ] == pytest.approx(
        data["raw_churn_probability"].mean()
    )


def test_predicted_churn_statistics(
    current_batch,
):

    statistics = calculate_prediction_statistics(
        current_batch.data
    )

    assert statistics[
        "predicted_churn_count"
    ] == current_batch.data[
        "prediction"
    ].sum()

    assert statistics[
        "predicted_churn_rate"
    ] == pytest.approx(
        current_batch.data["prediction"].mean()
    )


def test_actual_churn_statistics(
    current_batch,
):

    statistics = calculate_prediction_statistics(
        current_batch.data
    )

    assert statistics["labels_available"] is True

    assert statistics[
        "actual_churn_count"
    ] == 374

    assert statistics[
        "actual_churn_rate"
    ] == pytest.approx(374 / 1409)


def test_unlabeled_statistics(
    unlabeled_batch,
):

    statistics = calculate_prediction_statistics(
        unlabeled_batch.data
    )

    assert statistics["labels_available"] is False

    assert statistics["actual_churn_count"] is None

    assert statistics["actual_churn_rate"] is None


# ============================================================
# EVIDENTLY REPORTS
# ============================================================

def test_labeled_report_metric_count(
    stable_output,
):

    output, columns = stable_output

    assert len(columns) == 4

    assert len(output["metrics"]) == 5


def test_identical_distributions_are_stable(
    stable_output,
):

    output, columns = stable_output

    details = extract_prediction_drift_details(
        output,
        expected_columns=columns,
    )

    assert len(details) == 4

    assert not details[
        "drift_detected"
    ].any()


def test_unlabeled_report(
    reference_batch,
    unlabeled_batch,
):

    result, columns = (
        generate_prediction_drift_report(
            reference_batch.data,
            unlabeled_batch.data,
        )
    )

    assert columns == list(
        PREDICTION_DRIFT_COLUMNS
    )

    assert len(result.dict()["metrics"]) == 4

    details = extract_prediction_drift_details(
        result.dict(),
        expected_columns=columns,
    )

    assert len(details) == 3

    assert details[
        "distribution_type"
    ].eq("prediction").all()


def test_unlabeled_reference(
    reference_batch,
    current_batch,
):

    reference = reference_batch.data.drop(
        columns=["Churn"]
    )

    result, columns = (
        generate_prediction_drift_report(
            reference,
            current_batch.data,
        )
    )

    assert "Churn" not in columns

    assert len(result.dict()["metrics"]) == 4


def test_short_tenure_distribution_shift(
    reference_batch,
    short_tenure_batch,
):

    result, columns = (
        generate_prediction_drift_report(
            reference_batch.data,
            short_tenure_batch.data,
        )
    )

    details = extract_prediction_drift_details(
        result.dict(),
        expected_columns=columns,
    )

    probability = details.loc[
        details["distribution"].eq(
            "churn_probability"
        )
    ].iloc[0]

    assert bool(
        probability["drift_detected"]
    )

    target = details.loc[
        details["distribution"].eq("Churn")
    ].iloc[0]

    assert bool(target["drift_detected"])


# ============================================================
# METRIC PARSING
# ============================================================

def test_distribution_order(stable_output):

    output, columns = stable_output

    details = extract_prediction_drift_details(
        output,
        expected_columns=columns,
    )

    assert details[
        "distribution"
    ].tolist() == columns


def test_distribution_types(stable_output):

    output, columns = stable_output

    details = extract_prediction_drift_details(
        output,
        expected_columns=columns,
    )

    assert details[
        "distribution_type"
    ].eq("prediction").sum() == 3

    assert details[
        "distribution_type"
    ].eq("target").sum() == 1


def test_missing_metrics_rejected():

    with pytest.raises(ValueError):

        extract_prediction_drift_details(
            {},
            expected_columns=list(
                PREDICTION_DRIFT_COLUMNS
            ),
        )


def test_missing_distribution_metric(
    stable_metrics,
):

    output, columns = stable_metrics

    output["metrics"] = [
        metric
        for metric in output["metrics"]
        if metric["config"].get("column")
        != "prediction"
    ]

    with pytest.raises(
        ValueError,
        match="Missing prediction drift metrics",
    ):

        extract_prediction_drift_details(
            output,
            expected_columns=columns,
        )


def test_duplicate_distribution_metric(
    stable_metrics,
):

    output, columns = stable_metrics

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"].get("column")
        == "prediction"
    )

    output["metrics"].append(
        copy.deepcopy(metric)
    )

    with pytest.raises(
        ValueError,
        match="Duplicate drift column",
    ):

        extract_prediction_drift_details(
            output,
            expected_columns=columns,
        )


def test_unexpected_distribution_metric(
    stable_metrics,
):

    output, columns = stable_metrics

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"].get("column")
        == "prediction"
    )

    metric["config"]["column"] = "unknown"

    with pytest.raises(
        ValueError,
        match="Unexpected drift column",
    ):

        extract_prediction_drift_details(
            output,
            expected_columns=columns,
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        -0.1,
        None,
    ],
)
def test_invalid_drift_score(
    stable_metrics,
    value,
):

    output, columns = stable_metrics

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"].get("column")
        == "prediction"
    )

    metric["value"] = value

    with pytest.raises(ValueError):

        extract_prediction_drift_details(
            output,
            expected_columns=columns,
        )


def test_missing_aggregate_metric(
    stable_metrics,
):

    output, columns = stable_metrics

    output["metrics"] = [
        metric
        for metric in output["metrics"]
        if metric["config"]["type"]
        != DRIFT_COUNT_METRIC
    ]

    with pytest.raises(ValueError):

        extract_prediction_drift_details(
            output,
            expected_columns=columns,
        )


def test_duplicate_aggregate_metric(
    stable_metrics,
):

    output, columns = stable_metrics

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"]["type"]
        == DRIFT_COUNT_METRIC
    )

    output["metrics"].append(
        copy.deepcopy(metric)
    )

    with pytest.raises(ValueError):

        extract_prediction_drift_details(
            output,
            expected_columns=columns,
        )


def test_aggregate_count_mismatch(
    stable_metrics,
):

    output, columns = stable_metrics

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"]["type"]
        == DRIFT_COUNT_METRIC
    )

    metric["value"]["count"] = 1.0

    with pytest.raises(
        ValueError,
        match="Aggregate drift count mismatch",
    ):

        extract_prediction_drift_details(
            output,
            expected_columns=columns,
        )


def test_aggregate_share_mismatch(
    stable_metrics,
):

    output, columns = stable_metrics

    metric = next(
        metric
        for metric in output["metrics"]
        if metric["config"]["type"]
        == DRIFT_COUNT_METRIC
    )

    metric["value"]["share"] = 0.5

    with pytest.raises(
        ValueError,
        match="Aggregate drift share mismatch",
    ):

        extract_prediction_drift_details(
            output,
            expected_columns=columns,
        )


# ============================================================
# SUMMARY GENERATION
# ============================================================

def make_summary_details(
    prediction_flags,
    target_flag=None,
):

    distributions = list(
        PREDICTION_DRIFT_COLUMNS
    )

    flags = list(prediction_flags)

    types = ["prediction"] * 3

    if target_flag is not None:

        distributions.append("Churn")

        flags.append(target_flag)

        types.append("target")

    return pd.DataFrame({
        "distribution": distributions,
        "distribution_type": types,
        "drift_detected": flags,
    })


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([False, False, False], "PASS"),
        ([True, False, False], "WARNING"),
        ([True, True, False], "CRITICAL"),
        ([True, True, True], "CRITICAL"),
    ],
)
def test_prediction_summary_status(
    reference_batch,
    current_batch,
    flags,
    expected,
):

    details = make_summary_details(
        flags,
        target_flag=False,
    )

    summary = summarize_prediction_drift(
        reference_batch.data,
        current_batch.data,
        details,
        reference_batch.model_info,
        "baseline",
    )

    assert summary["prediction_status"] == expected

    assert summary[
        "prediction_drift_count"
    ] == sum(flags)


@pytest.mark.parametrize(
    "target_flag,expected",
    [
        (True, "DRIFTED"),
        (False, "STABLE"),
    ],
)
def test_target_summary_status(
    reference_batch,
    current_batch,
    target_flag,
    expected,
):

    details = make_summary_details(
        [False, False, False],
        target_flag=target_flag,
    )

    summary = summarize_prediction_drift(
        reference_batch.data,
        current_batch.data,
        details,
        reference_batch.model_info,
        "baseline",
    )

    assert summary["target_status"] == expected

    assert summary["target_available"] is True

    assert summary[
        "target_drift_detected"
    ] is target_flag


def test_missing_target_summary(
    reference_batch,
    unlabeled_batch,
):

    details = make_summary_details(
        [True, False, False]
    )

    summary = summarize_prediction_drift(
        reference_batch.data,
        unlabeled_batch.data,
        details,
        reference_batch.model_info,
        "baseline",
    )

    assert summary["target_available"] is False

    assert summary[
        "target_status"
    ] == "NOT_AVAILABLE"

    assert summary["target_drift_detected"] is None

    assert summary["actual_churn_rate_change"] is None

    assert summary["total_distributions"] == 3


def test_summary_rate_changes(
    reference_batch,
    short_tenure_batch,
):

    details = make_summary_details(
        [True, True, True],
        target_flag=True,
    )

    summary = summarize_prediction_drift(
        reference_batch.data,
        short_tenure_batch.data,
        details,
        reference_batch.model_info,
        "short_tenure",
    )

    expected = (
        short_tenure_batch.data["Churn"].mean()
        - reference_batch.data["Churn"].mean()
    )

    assert summary[
        "actual_churn_rate_change"
    ] == pytest.approx(expected)

    assert summary["total_drift_count"] == 4

    assert summary["total_drift_share"] == 1.0

    assert summary[
        "overall_distribution_status"
    ] == "CRITICAL"


def test_missing_prediction_distribution(
    reference_batch,
    current_batch,
):

    details = make_summary_details(
        [False, False, False],
        target_flag=False,
    )

    details = details.loc[
        ~details["distribution"].eq("prediction")
    ]

    with pytest.raises(ValueError):

        summarize_prediction_drift(
            reference_batch.data,
            current_batch.data,
            details,
            reference_batch.model_info,
            "baseline",
        )


# ============================================================
# SINGLE-SCENARIO REPORTS
# ============================================================

def test_single_scenario_report(
    reference_batch,
    current_batch,
    tmp_path,
):

    summary, details = (
        run_prediction_drift_monitoring(
            reference_batch,
            current_batch,
            scenario="baseline",
            reports_dir=tmp_path,
        )
    )

    assert len(details) == 4

    assert summary["scenario"] == "baseline"

    assert summary[
        "model_info"
    ] == reference_batch.model_info

    directory = tmp_path / "baseline"

    files = list(directory.glob("*"))

    assert len(files) == 4

    assert all(
        path.stat().st_size > 0
        for path in files
    )


def test_unlabeled_scenario_report(
    reference_batch,
    unlabeled_batch,
    tmp_path,
):

    summary, details = (
        run_prediction_drift_monitoring(
            reference_batch,
            unlabeled_batch,
            scenario="baseline",
            reports_dir=tmp_path,
        )
    )

    assert len(details) == 3

    assert summary[
        "target_status"
    ] == "NOT_AVAILABLE"

    path = (
        tmp_path
        / "baseline"
        / "prediction_drift_summary.json"
    )

    exported = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert exported[
        "target_drift_detected"
    ] is None


def test_unsupported_scenario(
    reference_batch,
    current_batch,
    tmp_path,
):

    with pytest.raises(
        ValueError,
        match="Unsupported monitoring scenario",
    ):

        run_prediction_drift_monitoring(
            reference_batch,
            current_batch,
            scenario="invalid",
            reports_dir=tmp_path,
        )


# ============================================================
# MULTI-SCENARIO INTEGRATION
# ============================================================

@pytest.fixture(scope="module")
def all_scenario_reports(
    partitions,
    tmp_path_factory,
):

    directory = tmp_path_factory.mktemp(
        "prediction_drift"
    )

    metadata = {
        "registered_model_name": "telecom-churn-classifier",
        "model_alias": "champion",
        "model_version": "2",
        "model_name": "xgboost",
        "calibration_method": "sigmoid",
        "classification_threshold": 0.5,
        "run_id": "mock-monitoring-run",
        "max_batch_size": 1000,
    }

    calls = []

    def mock_get_active_model_info(client):

        return copy.deepcopy(metadata)

    def mock_collect_predictions(
        raw,
        client,
        model_info,
        scenario,
        config=DEFAULT_MONITORING_CONFIG,
    ):

        calls.append(scenario)

        return make_mock_batch(
            raw,
            model_info,
            scenario,
        )

    with pytest.MonkeyPatch.context() as patch:

        patch.setattr(
            "src.prediction_drift_monitoring.get_active_model_info",
            mock_get_active_model_info,
        )

        patch.setattr(
            "src.prediction_drift_monitoring.collect_monitoring_predictions",
            mock_collect_predictions,
        )

        comparison, details = (
            run_all_prediction_drift_scenarios(
                reports_dir=directory,
                client=object(),
            )
        )

    return directory, comparison, details, calls


def test_all_scenario_count(
    all_scenario_reports,
):

    _, comparison, _, _ = all_scenario_reports

    assert len(comparison) == 5


def test_all_scenario_order(
    all_scenario_reports,
):

    _, comparison, _, _ = all_scenario_reports

    assert comparison[
        "scenario"
    ].tolist() == list(SUPPORTED_SCENARIOS)


def test_reference_predictions_reused(
    all_scenario_reports,
):

    _, _, _, calls = all_scenario_reports

    assert calls.count(
        "training_reference"
    ) == 1

    assert len(calls) == 6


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
def test_scenario_row_counts(
    all_scenario_reports,
    scenario,
    rows,
):

    _, comparison, _, _ = all_scenario_reports

    result = comparison.loc[
        comparison["scenario"].eq(scenario)
    ].iloc[0]

    assert result["reference_rows"] == 4225

    assert result["current_rows"] == rows


def test_total_distribution_evaluations(
    all_scenario_reports,
):

    _, _, details, _ = all_scenario_reports

    assert len(details) == 20


def test_unique_distribution_evaluations(
    all_scenario_reports,
):

    _, _, details, _ = all_scenario_reports

    assert not details.duplicated(
        subset=["scenario", "distribution"]
    ).any()


def test_distribution_count_consistency(
    all_scenario_reports,
):

    _, comparison, _, _ = all_scenario_reports

    assert comparison[
        "total_distributions"
    ].eq(4).all()

    assert comparison[
        "total_drift_count"
    ].between(0, 4).all()


def test_all_report_file_count(
    all_scenario_reports,
):

    directory, _, _, _ = all_scenario_reports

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
def test_scenario_report_exports(
    all_scenario_reports,
    scenario,
):

    directory, _, _, _ = all_scenario_reports

    filenames = [
        "prediction_drift_report.html",
        "prediction_drift_report.json",
        "prediction_drift_details.csv",
        "prediction_drift_summary.json",
    ]

    for filename in filenames:

        path = directory / scenario / filename

        assert path.exists()

        assert path.stat().st_size > 0


def test_comparison_csv(
    all_scenario_reports,
):

    directory, comparison, _, _ = (
        all_scenario_reports
    )

    exported = pd.read_csv(
        directory
        / "prediction_drift_scenario_comparison.csv"
    )

    pd.testing.assert_frame_equal(
        exported,
        comparison,
        check_dtype=False,
    )


def test_combined_details_csv(
    all_scenario_reports,
):

    directory, _, details, _ = (
        all_scenario_reports
    )

    exported = pd.read_csv(
        directory
        / "all_prediction_drift_details.csv"
    )

    pd.testing.assert_frame_equal(
        exported,
        details,
        check_dtype=False,
    )


def test_monitoring_summary_export(
    all_scenario_reports,
    partitions,
):

    directory, _, _, _ = all_scenario_reports

    summary = json.loads(
        (
            directory
            / "prediction_drift_monitoring_summary.json"
        ).read_text(encoding="utf-8")
    )

    assert summary["scenario_count"] == 5

    assert summary["dataset_sha256"] == (
        partitions.dataset_sha256
    )

    assert summary[
        "monitoring_mode"
    ] == "simulated_batch_monitoring"

    assert summary[
        "model_info"
    ]["model_version"] == "2"


@pytest.mark.parametrize(
    "scenario",
    SUPPORTED_SCENARIOS,
)
def test_scenario_dataset_fingerprint(
    all_scenario_reports,
    partitions,
    scenario,
):

    directory, _, _, _ = all_scenario_reports

    summary = json.loads(
        (
            directory
            / scenario
            / "prediction_drift_summary.json"
        ).read_text(encoding="utf-8")
    )

    assert summary["dataset_sha256"] == (
        partitions.dataset_sha256
    )
