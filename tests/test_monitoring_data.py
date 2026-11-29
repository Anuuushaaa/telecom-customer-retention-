
"""Tests for monitoring configuration and data preparation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.monitoring_config import (
    DATA_PATH,
    EXPECTED_DATASET_SHA256,
    RAW_FEATURES,
    ENGINEERED_FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    MONITORING_FEATURES,
    DEFAULT_MONITORING_CONFIG,
    MonitoringConfig,
    validate_monitoring_features,
)

from src.monitoring_data import (
    SUPPORTED_SCENARIOS,
    calculate_dataset_hash,
    load_original_dataset,
    load_monitoring_partitions,
    select_monitoring_scenario,
    prepare_monitoring_features,
    get_active_model_info,
    collect_monitoring_predictions,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def partitions():

    return load_monitoring_partitions()


@pytest.fixture
def validation_data(partitions):

    return partitions.validation.copy()


@pytest.fixture
def small_batch(validation_data):

    return validation_data.head(100).copy()


@pytest.fixture
def model_info():

    return {
        "registered_model_name": "telecom-churn-classifier",
        "model_alias": "champion",
        "model_version": "2",
        "model_uri": "models:/telecom-churn-classifier/2",
        "model_name": "xgboost",
        "calibration_method": "sigmoid",
        "classification_threshold": 0.5,
        "run_id": "test-run",
        "max_batch_size": 40,
    }


class MockMonitoringClient:

    def __init__(self, model_info):

        self.model_info = dict(model_info)
        self.calls = []
        self.ready = True
        self.reverse_predictions = False

    def get_readiness(self):

        return {
            "status": "ready" if self.ready else "not_ready",
            "model_loaded": self.ready,
        }

    def get_model_info(self):

        return dict(self.model_info)

    def predict_batch(
        self,
        customers,
        classification_threshold=None,
    ):

        self.calls.append(len(customers))

        threshold = classification_threshold

        predictions = []

        for customer in customers:

            probability = 0.6

            prediction = int(
                probability >= threshold
            )

            predictions.append({
                "customerID": customer["customerID"],
                "raw_churn_probability": 0.65,
                "churn_probability": probability,
                "prediction": prediction,
                "prediction_label": (
                    "Churn"
                    if prediction
                    else "No Churn"
                ),
                "classification_threshold": threshold,
                "model_name": self.model_info["model_name"],
                "calibration_method": (
                    self.model_info["calibration_method"]
                ),
            })

        if self.reverse_predictions:

            predictions.reverse()

        churn_count = sum(
            row["prediction"]
            for row in predictions
        )

        return {
            "total_customers": len(customers),
            "predicted_churn": churn_count,
            "predicted_no_churn": (
                len(customers) - churn_count
            ),
            "predictions": predictions,
        }


# ============================================================
# CONFIGURATION TESTS
# ============================================================

def test_default_configuration():

    assert DEFAULT_MONITORING_CONFIG.drift_warning == 0.30
    assert DEFAULT_MONITORING_CONFIG.drift_critical == 0.50
    assert DEFAULT_MONITORING_CONFIG.minimum_monitoring_rows == 100


def test_monitoring_feature_validation():

    assert validate_monitoring_features() is True


def test_raw_feature_count():

    assert len(RAW_FEATURES) == 19


def test_engineered_feature_count():

    assert len(ENGINEERED_FEATURES) == 4


def test_total_feature_count():

    assert len(MONITORING_FEATURES) == 23


def test_feature_types_are_disjoint():

    assert not (
        set(NUMERICAL_FEATURES)
        & set(CATEGORICAL_FEATURES)
    )


def test_feature_types_are_complete():

    assert (
        set(NUMERICAL_FEATURES)
        | set(CATEGORICAL_FEATURES)
    ) == set(MONITORING_FEATURES)


def test_identifier_excluded():

    assert "customerID" not in MONITORING_FEATURES


def test_target_excluded():

    assert "Churn" not in MONITORING_FEATURES


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf"), True, "0.3"],
)
def test_invalid_drift_threshold(value):

    with pytest.raises(ValueError):

        MonitoringConfig(
            drift_warning=value
        )


def test_reversed_thresholds():

    with pytest.raises(ValueError):

        MonitoringConfig(
            drift_warning=0.6,
            drift_critical=0.5,
        )


def test_equal_thresholds():

    with pytest.raises(ValueError):

        MonitoringConfig(
            recall_warning=0.1,
            recall_critical=0.1,
        )


@pytest.mark.parametrize(
    "value",
    [0, 1, -10, True, 10.5],
)
def test_invalid_minimum_rows(value):

    with pytest.raises(ValueError):

        MonitoringConfig(
            minimum_monitoring_rows=value
        )


# ============================================================
# DATASET INTEGRITY TESTS
# ============================================================

def test_original_dataset_hash():

    assert (
        calculate_dataset_hash(DATA_PATH)
        == EXPECTED_DATASET_SHA256
    )


def test_original_dataset_rows():

    raw, fingerprint = load_original_dataset()

    assert len(raw) == 7043
    assert fingerprint == EXPECTED_DATASET_SHA256


def test_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_original_dataset(
            tmp_path / "missing.csv"
        )


def test_modified_dataset_rejected(tmp_path):

    modified_path = tmp_path / "modified.csv"

    modified_path.write_bytes(
        DATA_PATH.read_bytes() + b"\n"
    )

    with pytest.raises(
        ValueError,
        match="fingerprint mismatch",
    ):

        load_original_dataset(modified_path)


def test_reference_partition_size(partitions):

    assert len(partitions.reference) == 4225


def test_validation_partition_size(partitions):

    assert len(partitions.validation) == 1409


def test_reserved_test_size(partitions):

    assert partitions.test_row_count == 1409


def test_partition_disjointness(partitions):

    reference_ids = set(
        partitions.reference["customerID"]
    )

    validation_ids = set(
        partitions.validation["customerID"]
    )

    assert not reference_ids & validation_ids


def test_partition_reproducibility(partitions):

    repeated = load_monitoring_partitions()

    pd.testing.assert_frame_equal(
        partitions.reference,
        repeated.reference,
    )

    pd.testing.assert_frame_equal(
        partitions.validation,
        repeated.validation,
    )


def test_original_service_categories_preserved(partitions):

    assert "No internet service" in set(
        partitions.reference["OnlineSecurity"]
    )


# ============================================================
# MONITORING SCENARIO TESTS
# ============================================================

@pytest.mark.parametrize(
    "scenario,expected_rows",
    [
        ("baseline", 1409),
        ("short_tenure", 419),
        ("month_to_month", 776),
        ("fiber_optic", 640),
        ("high_monthly_charges", 570),
    ],
)
def test_scenario_counts(
    validation_data,
    scenario,
    expected_rows,
):

    selected = select_monitoring_scenario(
        validation_data,
        scenario=scenario,
    )

    assert len(selected) == expected_rows


@pytest.mark.parametrize(
    "scenario",
    SUPPORTED_SCENARIOS,
)
def test_scenarios_use_original_customers(
    validation_data,
    scenario,
):

    selected = select_monitoring_scenario(
        validation_data,
        scenario=scenario,
    )

    assert set(
        selected["customerID"]
    ).issubset(
        set(validation_data["customerID"])
    )

    assert selected["customerID"].is_unique


def test_short_tenure_filter(validation_data):

    selected = select_monitoring_scenario(
        validation_data,
        scenario="short_tenure",
    )

    assert selected["tenure"].le(12).all()


def test_month_to_month_filter(validation_data):

    selected = select_monitoring_scenario(
        validation_data,
        scenario="month_to_month",
    )

    assert selected["Contract"].eq(
        "Month-to-month"
    ).all()


def test_fiber_optic_filter(validation_data):

    selected = select_monitoring_scenario(
        validation_data,
        scenario="fiber_optic",
    )

    assert selected["InternetService"].eq(
        "Fiber optic"
    ).all()


def test_high_charges_filter(validation_data):

    selected = select_monitoring_scenario(
        validation_data,
        scenario="high_monthly_charges",
    )

    assert selected["MonthlyCharges"].ge(80).all()


def test_unknown_scenario(validation_data):

    with pytest.raises(ValueError):

        select_monitoring_scenario(
            validation_data,
            scenario="unknown",
        )


def test_insufficient_scenario_rows(validation_data):

    config = replace(
        DEFAULT_MONITORING_CONFIG,
        minimum_monitoring_rows=1500,
    )

    with pytest.raises(ValueError):

        select_monitoring_scenario(
            validation_data,
            scenario="baseline",
            config=config,
        )


def test_scenario_does_not_mutate_input(validation_data):

    original = validation_data.copy(deep=True)

    select_monitoring_scenario(
        validation_data,
        scenario="short_tenure",
    )

    pd.testing.assert_frame_equal(
        validation_data,
        original,
    )


# ============================================================
# FEATURE PREPARATION TESTS
# ============================================================

def test_monitoring_feature_columns(small_batch):

    prepared = prepare_monitoring_features(
        small_batch
    )

    expected = (
        {"customerID", "Churn"}
        | set(MONITORING_FEATURES)
    )

    assert set(prepared.columns) == expected


def test_monitoring_feature_row_count(small_batch):

    prepared = prepare_monitoring_features(
        small_batch
    )

    assert len(prepared) == len(small_batch)


def test_customer_alignment(small_batch):

    prepared = prepare_monitoring_features(
        small_batch
    )

    assert (
        prepared["customerID"].tolist()
        == small_batch["customerID"].tolist()
    )


def test_numerical_features_finite(small_batch):

    prepared = prepare_monitoring_features(
        small_batch
    )

    assert np.isfinite(
        prepared[list(NUMERICAL_FEATURES)]
        .to_numpy()
    ).all()


def test_categorical_features_are_strings(small_batch):

    prepared = prepare_monitoring_features(
        small_batch
    )

    for column in CATEGORICAL_FEATURES:

        assert prepared[column].map(
            lambda value: isinstance(value, str)
        ).all()


def test_target_encoding(small_batch):

    prepared = prepare_monitoring_features(
        small_batch
    )

    expected = (
        small_batch["Churn"]
        .map({"Yes": 1, "No": 0})
        .tolist()
    )

    assert prepared["Churn"].tolist() == expected


def test_unlabeled_monitoring(small_batch):

    unlabeled = small_batch.drop(
        columns=["Churn"]
    )

    prepared = prepare_monitoring_features(
        unlabeled
    )

    assert "Churn" not in prepared.columns
    assert len(prepared) == len(unlabeled)


def test_invalid_target_rejected(small_batch):

    small_batch.loc[
        small_batch.index[0],
        "Churn",
    ] = "Unknown"

    with pytest.raises(ValueError):

        prepare_monitoring_features(
            small_batch
        )


def test_duplicate_customer_rejected(small_batch):

    small_batch.loc[
        small_batch.index[1],
        "customerID",
    ] = small_batch.iloc[0]["customerID"]

    with pytest.raises(ValueError):

        prepare_monitoring_features(
            small_batch
        )


def test_missing_feature_rejected(small_batch):

    invalid = small_batch.drop(
        columns=["MonthlyCharges"]
    )

    with pytest.raises(ValueError):

        prepare_monitoring_features(invalid)


def test_negative_charges_rejected(small_batch):

    small_batch.loc[
        small_batch.index[0],
        "MonthlyCharges",
    ] = -10.0

    with pytest.raises(ValueError):

        prepare_monitoring_features(
            small_batch
        )


def test_invalid_category_rejected(small_batch):

    small_batch.loc[
        small_batch.index[0],
        "Contract",
    ] = "Invalid"

    with pytest.raises(ValueError):

        prepare_monitoring_features(
            small_batch
        )


def test_small_batch_rejected(small_batch):

    with pytest.raises(ValueError):

        prepare_monitoring_features(
            small_batch.head(10)
        )


def test_feature_preparation_preserves_input(small_batch):

    original = small_batch.copy(deep=True)

    prepare_monitoring_features(
        small_batch
    )

    pd.testing.assert_frame_equal(
        small_batch,
        original,
    )


# ============================================================
# MODEL METADATA TESTS
# ============================================================

def test_active_model_metadata(model_info):

    client = MockMonitoringClient(model_info)

    assert get_active_model_info(client) == model_info


def test_unready_api_rejected(model_info):

    client = MockMonitoringClient(model_info)

    client.ready = False

    with pytest.raises(RuntimeError):

        get_active_model_info(client)


def test_incorrect_model_alias(model_info):

    model_info["model_alias"] = "challenger"

    client = MockMonitoringClient(model_info)

    with pytest.raises(ValueError):

        get_active_model_info(client)


def test_incorrect_registered_model(model_info):

    model_info["registered_model_name"] = "unknown"

    client = MockMonitoringClient(model_info)

    with pytest.raises(ValueError):

        get_active_model_info(client)


def test_missing_model_metadata(model_info):

    del model_info["run_id"]

    client = MockMonitoringClient(model_info)

    with pytest.raises(ValueError):

        get_active_model_info(client)


# ============================================================
# PREDICTION COLLECTION TESTS
# ============================================================

def test_monitoring_prediction_collection(
    small_batch,
    model_info,
):

    client = MockMonitoringClient(model_info)

    batch = collect_monitoring_predictions(
        raw=small_batch,
        client=client,
        model_info=model_info,
        scenario="baseline",
    )

    assert len(batch.data) == 100
    assert batch.labels_available is True
    assert batch.scenario == "baseline"
    assert batch.model_info == model_info

    assert batch.data[
        "churn_probability"
    ].eq(0.6).all()

    assert batch.data[
        "prediction"
    ].eq(1).all()


def test_chunked_monitoring_predictions(
    small_batch,
    model_info,
):

    client = MockMonitoringClient(model_info)

    collect_monitoring_predictions(
        raw=small_batch,
        client=client,
        model_info=model_info,
        scenario="baseline",
    )

    assert client.calls == [40, 40, 20]


def test_prediction_customer_alignment(
    small_batch,
    model_info,
):

    client = MockMonitoringClient(model_info)

    batch = collect_monitoring_predictions(
        raw=small_batch,
        client=client,
        model_info=model_info,
        scenario="baseline",
    )

    assert (
        batch.data["customerID"].tolist()
        == small_batch["customerID"].tolist()
    )


def test_misaligned_predictions_rejected(
    small_batch,
    model_info,
):

    from frontend.api_client import APIClientError

    client = MockMonitoringClient(model_info)

    client.reverse_predictions = True

    with pytest.raises(
        APIClientError,
        match="misaligned",
    ):

        collect_monitoring_predictions(
            raw=small_batch,
            client=client,
            model_info=model_info,
            scenario="baseline",
        )


def test_unlabeled_prediction_collection(
    small_batch,
    model_info,
):

    client = MockMonitoringClient(model_info)

    batch = collect_monitoring_predictions(
        raw=small_batch.drop(columns=["Churn"]),
        client=client,
        model_info=model_info,
        scenario="unlabeled",
    )

    assert batch.labels_available is False
    assert "Churn" not in batch.data.columns


def test_model_version_preserved(
    small_batch,
    model_info,
):

    client = MockMonitoringClient(model_info)

    batch = collect_monitoring_predictions(
        raw=small_batch,
        client=client,
        model_info=model_info,
        scenario="baseline",
    )

    assert batch.data[
        "model_version"
    ].eq("2").all()

    assert batch.data[
        "model_run_id"
    ].eq("test-run").all()


def test_changed_model_rejected(
    small_batch,
    model_info,
):

    from frontend.api_client import APIClientError

    client = MockMonitoringClient(model_info)

    client.model_info["model_version"] = "3"

    with pytest.raises(APIClientError):

        collect_monitoring_predictions(
            raw=small_batch,
            client=client,
            model_info=model_info,
            scenario="baseline",
        )
