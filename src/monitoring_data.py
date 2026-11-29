
"""
Dataset preparation and model inference for monitoring.

Uses the original IBM Telco Customer Churn dataset and
the existing production API.

Population drift scenarios use subsets of existing
validation records rather than fabricated customers.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from src.monitoring_config import (
    DATA_PATH,
    EXPECTED_DATASET_SHA256,
    EXPECTED_DATASET_ROWS,
    EXPECTED_TRAIN_ROWS,
    EXPECTED_VALIDATION_ROWS,
    EXPECTED_TEST_ROWS,
    RANDOM_STATE,
    TEST_SIZE,
    VALIDATION_SIZE,
    MONITORING_FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    REGISTERED_MODEL_NAME,
    MODEL_ALIAS,
    DEFAULT_MONITORING_CONFIG,
)

from src.preprocessing import (
    prepare_raw_data,
    split_train_validation_test,
)

from src.feature_engineering import engineer_features

from frontend.api_client import TelecomAPIClient

from frontend.batch_prediction import (
    validate_batch_dataframe,
    run_batch_prediction,
)


# ============================================================
# MONITORING DATA CONTAINERS
# ============================================================

@dataclass
class MonitoringPartitions:
    """Original customer records in monitoring partitions."""

    reference: pd.DataFrame
    validation: pd.DataFrame
    dataset_sha256: str
    test_row_count: int


@dataclass
class MonitoringBatch:
    """Prepared features, predictions and optional labels."""

    data: pd.DataFrame
    model_info: dict
    scenario: str
    labels_available: bool


# ============================================================
# DATASET INTEGRITY
# ============================================================

def calculate_dataset_hash(path):

    path = Path(path)

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_original_dataset(data_path=DATA_PATH):

    data_path = Path(data_path)

    if not data_path.is_file():

        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    dataset_hash = calculate_dataset_hash(
        data_path
    )

    if dataset_hash != EXPECTED_DATASET_SHA256:

        raise ValueError(
            "Dataset SHA-256 fingerprint mismatch."
        )

    raw = pd.read_csv(
        data_path,
        dtype={
            "customerID": str,
            "TotalCharges": str,
        },
        keep_default_na=False,
    )

    if len(raw) != EXPECTED_DATASET_ROWS:

        raise ValueError(
            "Unexpected original dataset row count."
        )

    prepare_raw_data(
        raw,
        require_target=True,
    )

    return raw, dataset_hash


# ============================================================
# PARTITION PREPARATION
# ============================================================

def load_monitoring_partitions(
    data_path=DATA_PATH,
):

    raw, dataset_hash = load_original_dataset(
        data_path
    )

    cleaned = prepare_raw_data(
        raw,
        require_target=True,
    )

    train, validation, test = (
        split_train_validation_test(
            cleaned,
            test_size=TEST_SIZE,
            validation_size=VALIDATION_SIZE,
            random_state=RANDOM_STATE,
        )
    )

    expected_counts = (
        EXPECTED_TRAIN_ROWS,
        EXPECTED_VALIDATION_ROWS,
        EXPECTED_TEST_ROWS,
    )

    actual_counts = (
        len(train),
        len(validation),
        len(test),
    )

    if actual_counts != expected_counts:

        raise ValueError(
            "Unexpected dataset partition sizes."
        )

    train_ids = set(train["customerID"])
    validation_ids = set(validation["customerID"])
    test_ids = set(test["customerID"])

    if (
        train_ids & validation_ids
        or train_ids & test_ids
        or validation_ids & test_ids
    ):

        raise ValueError(
            "Customer overlap detected between partitions."
        )

    if (
        train_ids | validation_ids | test_ids
        != set(raw["customerID"])
    ):

        raise ValueError(
            "Partition customer coverage mismatch."
        )

    # Recover original, unnormalized customer records
    # for strict API schema validation.

    indexed_raw = raw.set_index(
        "customerID",
        drop=False,
        verify_integrity=True,
    )

    reference_raw = indexed_raw.loc[
        train["customerID"].tolist()
    ].reset_index(drop=True)

    validation_raw = indexed_raw.loc[
        validation["customerID"].tolist()
    ].reset_index(drop=True)

    return MonitoringPartitions(
        reference=reference_raw,
        validation=validation_raw,
        dataset_sha256=dataset_hash,
        test_row_count=len(test),
    )


# ============================================================
# MONITORING SCENARIOS
# ============================================================

SUPPORTED_SCENARIOS = (
    "baseline",
    "short_tenure",
    "month_to_month",
    "fiber_optic",
    "high_monthly_charges",
)


def select_monitoring_scenario(
    validation,
    scenario="baseline",
    config=DEFAULT_MONITORING_CONFIG,
):

    if scenario not in SUPPORTED_SCENARIOS:

        raise ValueError(
            f"Unsupported monitoring scenario: {scenario}"
        )

    prepare_raw_data(
        validation,
        require_target=True,
    )

    if scenario == "baseline":

        selected = validation.copy()

    elif scenario == "short_tenure":

        selected = validation.loc[
            validation["tenure"] <= 12
        ].copy()

    elif scenario == "month_to_month":

        selected = validation.loc[
            validation["Contract"] == "Month-to-month"
        ].copy()

    elif scenario == "fiber_optic":

        selected = validation.loc[
            validation["InternetService"] == "Fiber optic"
        ].copy()

    else:

        selected = validation.loc[
            validation["MonthlyCharges"] >= 80
        ].copy()

    if len(selected) < config.minimum_monitoring_rows:

        raise ValueError(
            "Selected monitoring scenario contains "
            "insufficient customer records."
        )

    return selected.reset_index(drop=True)


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_monitoring_features(
    raw,
    config=DEFAULT_MONITORING_CONFIG,
):

    if len(raw) < config.minimum_monitoring_rows:

        raise ValueError(
            "Insufficient monitoring records."
        )

    # Reuse strict production customer validation.

    customers, _ = validate_batch_dataframe(raw)

    customer_data = pd.DataFrame(customers)

    labels_available = "Churn" in raw.columns

    if labels_available:

        if not raw["Churn"].isin(["Yes", "No"]).all():

            raise ValueError(
                "Invalid monitoring target labels."
            )

        customer_data["Churn"] = (
            raw["Churn"].to_numpy()
        )

    cleaned = prepare_raw_data(
        customer_data,
        require_target=labels_available,
    )

    engineered = engineer_features(cleaned)

    features = engineered[
        list(MONITORING_FEATURES)
    ].copy()

    for column in NUMERICAL_FEATURES:

        features[column] = pd.to_numeric(
            features[column],
            errors="raise",
        ).astype(float)

        if not np.isfinite(
            features[column]
        ).all():

            raise ValueError(
                f"Non-finite monitoring feature: {column}"
            )

    for column in CATEGORICAL_FEATURES:

        if features[column].isna().any():

            raise ValueError(
                f"Missing categorical feature: {column}"
            )

        features[column] = (
            features[column].astype(str)
        )

    features.insert(
        0,
        "customerID",
        customer_data["customerID"].to_numpy(),
    )

    if labels_available:

        features["Churn"] = (
            customer_data["Churn"]
            .map({"Yes": 1, "No": 0})
            .astype(int)
            .to_numpy()
        )

    return features


# ============================================================
# ACTIVE MODEL VERIFICATION
# ============================================================

def get_active_model_info(client):

    readiness = client.get_readiness()

    if (
        readiness.get("status") != "ready"
        or not readiness.get("model_loaded")
    ):

        raise RuntimeError(
            "Prediction API is not ready."
        )

    model_info = client.get_model_info()

    required_fields = {
        "registered_model_name",
        "model_alias",
        "model_version",
        "model_name",
        "calibration_method",
        "classification_threshold",
        "run_id",
        "max_batch_size",
    }

    missing = required_fields - set(model_info)

    if missing:

        raise ValueError(
            f"Missing model metadata: {sorted(missing)}"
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
            "Unexpected active model alias."
        )

    return model_info


# ============================================================
# MONITORING INFERENCE
# ============================================================

def collect_monitoring_predictions(
    raw,
    client,
    model_info,
    scenario,
    config=DEFAULT_MONITORING_CONFIG,
):

    features = prepare_monitoring_features(
        raw,
        config=config,
    )

    customers, _ = validate_batch_dataframe(raw)

    threshold = float(
        model_info["classification_threshold"]
    )

    predictions = run_batch_prediction(
        client=client,
        customers=customers,
        threshold=threshold,
        model_info=model_info,
    )

    prediction_columns = [
        "customerID",
        "raw_churn_probability",
        "churn_probability",
        "prediction",
        "classification_threshold",
        "model_name",
        "calibration_method",
        "model_version",
        "model_run_id",
    ]

    prediction_data = predictions[
        prediction_columns
    ].copy()

    if (
        features["customerID"].tolist()
        != prediction_data["customerID"].tolist()
    ):

        raise ValueError(
            "Monitoring prediction alignment mismatch."
        )

    result = features.merge(
        prediction_data,
        on="customerID",
        how="inner",
        validate="one_to_one",
        sort=False,
    )

    if len(result) != len(raw):

        raise ValueError(
            "Monitoring prediction row count mismatch."
        )

    if client.get_model_info() != model_info:

        raise RuntimeError(
            "Active model changed during monitoring."
        )

    return MonitoringBatch(
        data=result,
        model_info=dict(model_info),
        scenario=scenario,
        labels_available="Churn" in result.columns,
    )


# ============================================================
# REFERENCE AND CURRENT BATCHES
# ============================================================

def prepare_monitoring_batches(
    scenario="baseline",
    data_path=DATA_PATH,
    client=None,
    config=DEFAULT_MONITORING_CONFIG,
):

    client = (
        client
        if client is not None
        else TelecomAPIClient()
    )

    partitions = load_monitoring_partitions(
        data_path
    )

    current_raw = select_monitoring_scenario(
        partitions.validation,
        scenario=scenario,
        config=config,
    )

    model_info = get_active_model_info(client)

    reference = collect_monitoring_predictions(
        raw=partitions.reference,
        client=client,
        model_info=model_info,
        scenario="training_reference",
        config=config,
    )

    current = collect_monitoring_predictions(
        raw=current_raw,
        client=client,
        model_info=model_info,
        scenario=scenario,
        config=config,
    )

    if client.get_model_info() != model_info:

        raise RuntimeError(
            "Active model changed between monitoring batches."
        )

    return reference, current


# ============================================================
# VERIFICATION
# ============================================================

def main():

    print("=" * 65)
    print("MONITORING DATA PREPARATION")
    print("=" * 65)

    partitions = load_monitoring_partitions()

    print(
        "Dataset SHA-256:",
        partitions.dataset_sha256,
    )

    print(
        "Reference customers:",
        len(partitions.reference),
    )

    print(
        "Validation customers:",
        len(partitions.validation),
    )

    print(
        "Reserved test customers:",
        partitions.test_row_count,
    )

    print("\nMonitoring scenarios:")

    for scenario in SUPPORTED_SCENARIOS:

        selected = select_monitoring_scenario(
            partitions.validation,
            scenario=scenario,
        )

        print(
            f"  {scenario}: {len(selected)} customers"
        )

    print("\nCollecting champion predictions...")

    reference, current = prepare_monitoring_batches(
        scenario="baseline"
    )

    print(
        "Active model:",
        current.model_info["model_name"],
    )

    print(
        "Model version:",
        current.model_info["model_version"],
    )

    print(
        "Calibration:",
        current.model_info["calibration_method"],
    )

    print(
        "Reference prediction rows:",
        len(reference.data),
    )

    print(
        "Current prediction rows:",
        len(current.data),
    )

    print(
        "Monitoring features:",
        len(MONITORING_FEATURES),
    )

    print(
        "Labels available:",
        current.labels_available,
    )

    print(
        "Reference mean churn probability:",
        round(
            reference.data["churn_probability"].mean(),
            6,
        ),
    )

    print(
        "Current mean churn probability:",
        round(
            current.data["churn_probability"].mean(),
            6,
        ),
    )

    print(
        "\nMonitoring data preparation successful."
    )


if __name__ == "__main__":

    main()
