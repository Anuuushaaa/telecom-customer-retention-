
"""Tests for telecom data quality monitoring."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.monitoring_config import (
    DEFAULT_MONITORING_CONFIG,
)

from src.monitoring_data import (
    load_monitoring_partitions,
)

from src.data_quality_monitoring import (
    calculate_quality_status,
    get_missing_mask,
    calculate_missing_values,
    assess_raw_data_quality,
    generate_evidently_quality_report,
    write_json_report,
    run_data_quality_monitoring,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def partitions():

    return load_monitoring_partitions()


@pytest.fixture
def batch(partitions):

    return (
        partitions.validation
        .head(100)
        .reset_index(drop=True)
        .copy()
    )


@pytest.fixture
def reference(partitions):

    return (
        partitions.reference
        .head(100)
        .reset_index(drop=True)
        .copy()
    )


# ============================================================
# QUALITY STATUS TESTS
# ============================================================

@pytest.mark.parametrize(
    "rate,expected",
    [
        (0.0, "PASS"),
        (0.001, "WARNING"),
        (0.01, "WARNING"),
        (0.0499, "WARNING"),
        (0.05, "CRITICAL"),
        (0.10, "CRITICAL"),
        (1.0, "CRITICAL"),
    ],
)
def test_quality_status(rate, expected):

    assert calculate_quality_status(
        rate
    ) == expected


@pytest.mark.parametrize(
    "rate",
    [
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
    ],
)
def test_invalid_quality_rate(rate):

    with pytest.raises(ValueError):

        calculate_quality_status(rate)


def test_custom_quality_thresholds():

    config = replace(
        DEFAULT_MONITORING_CONFIG,
        invalid_records_warning=0.02,
        invalid_records_critical=0.10,
    )

    assert calculate_quality_status(
        0.01,
        config=config,
    ) == "PASS"

    assert calculate_quality_status(
        0.05,
        config=config,
    ) == "WARNING"

    assert calculate_quality_status(
        0.10,
        config=config,
    ) == "CRITICAL"


# ============================================================
# MISSING VALUE TESTS
# ============================================================

def test_missing_mask():

    values = pd.Series([
        None,
        np.nan,
        "",
        "   ",
        "Valid",
        0,
    ])

    result = get_missing_mask(values)

    assert result.tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
    ]


def test_missing_values_count(batch):

    batch.loc[0, "TotalCharges"] = ""
    batch.loc[1, "TotalCharges"] = ""

    result = calculate_missing_values(batch)

    expected = int(
        get_missing_mask(
            batch["TotalCharges"]
        ).sum()
    )

    assert (
        result["TotalCharges"]["missing_count"]
        == expected
    )

    assert (
        result["TotalCharges"]["missing_rate"]
        == expected / len(batch)
    )


def test_empty_missing_values():

    dataframe = pd.DataFrame(
        columns=["MonthlyCharges"]
    )

    result = calculate_missing_values(
        dataframe
    )

    assert (
        result["MonthlyCharges"]["missing_count"]
        == 0
    )

    assert (
        result["MonthlyCharges"]["missing_rate"]
        == 0.0
    )


# ============================================================
# ORIGINAL DATA QUALITY
# ============================================================

def test_reference_quality(partitions):

    result = assess_raw_data_quality(
        partitions.reference
    )

    assert result["total_rows"] == 4225
    assert result["valid_rows"] == 4225
    assert result["invalid_rows"] == 0
    assert result["invalid_rate"] == 0.0
    assert result["status"] == "PASS"


def test_validation_quality(partitions):

    result = assess_raw_data_quality(
        partitions.validation
    )

    assert result["total_rows"] == 1409
    assert result["valid_rows"] == 1409
    assert result["invalid_rows"] == 0
    assert result["status"] == "PASS"


def test_reference_legitimate_blank_charges(
    partitions,
):

    result = assess_raw_data_quality(
        partitions.reference
    )

    assert (
        result["legitimate_blank_total_charges"]
        == 7
    )


def test_current_legitimate_blank_charges(
    partitions,
):

    result = assess_raw_data_quality(
        partitions.validation
    )

    assert (
        result["legitimate_blank_total_charges"]
        == 1
    )


def test_original_customer_ids_unique(partitions):

    result = assess_raw_data_quality(
        partitions.reference
    )

    assert result["duplicate_customer_rows"] == 0


def test_quality_preserves_input(batch):

    original = batch.copy(deep=True)

    assess_raw_data_quality(batch)

    pd.testing.assert_frame_equal(
        batch,
        original,
    )


# ============================================================
# STRUCTURAL VALIDATION
# ============================================================

def test_non_dataframe_rejected():

    with pytest.raises(TypeError):

        assess_raw_data_quality([])


def test_empty_dataset(batch):

    result = assess_raw_data_quality(
        batch.head(0)
    )

    assert result["status"] == "CRITICAL"
    assert result["total_rows"] == 0
    assert result["invalid_rate"] is None
    assert result["structural_errors"]


def test_missing_required_column(batch):

    invalid = batch.drop(
        columns=["MonthlyCharges"]
    )

    result = assess_raw_data_quality(
        invalid
    )

    assert result["status"] == "CRITICAL"
    assert result["invalid_rows"] == 100

    assert (
        "MonthlyCharges"
        in result["missing_columns"]
    )


def test_duplicate_columns(batch):

    invalid = pd.concat(
        [
            batch,
            batch[["MonthlyCharges"]],
        ],
        axis=1,
    )

    result = assess_raw_data_quality(
        invalid
    )

    assert result["status"] == "CRITICAL"

    assert (
        "MonthlyCharges"
        in result["duplicate_columns"]
    )


def test_extra_columns_allowed(batch):

    batch["AdditionalInformation"] = "Extra"

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 0
    assert result["status"] == "PASS"


# ============================================================
# CUSTOMER IDENTIFIER TESTS
# ============================================================

def test_duplicate_customer_ids(batch):

    batch.loc[1, "customerID"] = (
        batch.loc[0, "customerID"]
    )

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 2
    assert result["duplicate_customer_rows"] == 2
    assert result["status"] == "WARNING"


def test_duplicate_ids_after_stripping(batch):

    batch.loc[1, "customerID"] = (
        "  " + batch.loc[0, "customerID"] + "  "
    )

    result = assess_raw_data_quality(batch)

    assert result["duplicate_customer_rows"] == 2


@pytest.mark.parametrize(
    "value",
    ["", "   ", None],
)
def test_missing_customer_id(batch, value):

    batch.loc[0, "customerID"] = value

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 1
    assert result["status"] == "WARNING"


# ============================================================
# NUMERICAL VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "column,value",
    [
        ("MonthlyCharges", -1.0),
        ("MonthlyCharges", np.nan),
        ("MonthlyCharges", np.inf),
        ("MonthlyCharges", -np.inf),
        ("tenure", -1),
        ("SeniorCitizen", 2),
        ("SeniorCitizen", -1),
        ("TotalCharges", "-100"),
        ("TotalCharges", "invalid"),
        ("TotalCharges", "inf"),
        ("TotalCharges", "nan"),
    ],
)
def test_invalid_numerical_values(
    batch,
    column,
    value,
):

    batch.loc[0, column] = value

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 1
    assert result["status"] == "WARNING"
    assert 0 in result["invalid_row_positions"]


def test_fractional_tenure(batch):

    batch["tenure"] = batch["tenure"].astype(float)

    batch.loc[0, "tenure"] = 2.5

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] >= 1
    assert 0 in result["invalid_row_positions"]


def test_blank_charges_with_positive_tenure(batch):

    batch.loc[0, "tenure"] = 12
    batch.loc[0, "TotalCharges"] = ""

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 1


def test_blank_charges_with_zero_tenure(batch):

    batch.loc[0, "tenure"] = 0
    batch.loc[0, "TotalCharges"] = ""

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 0

    assert (
        result["legitimate_blank_total_charges"]
        >= 1
    )


def test_whitespace_charges_with_zero_tenure(batch):

    batch.loc[0, "tenure"] = 0
    batch.loc[0, "TotalCharges"] = "   "

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 0


# ============================================================
# CATEGORICAL AND TARGET VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "column,value",
    [
        ("Contract", "Invalid"),
        ("gender", "Unknown"),
        ("InternetService", "Unknown"),
        ("PaymentMethod", "Unknown"),
        ("PhoneService", "Maybe"),
        ("OnlineSecurity", ""),
        ("Partner", None),
    ],
)
def test_invalid_categories(
    batch,
    column,
    value,
):

    batch.loc[0, column] = value

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 1
    assert result["status"] == "WARNING"


def test_invalid_target(batch):

    batch.loc[0, "Churn"] = "Unknown"

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 1

    assert (
        result["issue_counts"]["invalid_target_label"]
        == 1
    )


def test_missing_target_value(batch):

    batch.loc[0, "Churn"] = None

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 1


def test_unlabeled_data(batch):

    unlabeled = batch.drop(
        columns=["Churn"]
    )

    result = assess_raw_data_quality(
        unlabeled
    )

    assert result["labels_available"] is False
    assert result["invalid_rows"] == 0
    assert result["status"] == "PASS"


# ============================================================
# INVALID RECORD AGGREGATION
# ============================================================

def test_multiple_errors_in_same_record(batch):

    batch.loc[0, "Contract"] = "Invalid"
    batch.loc[0, "MonthlyCharges"] = -50.0
    batch.loc[0, "Churn"] = "Unknown"

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 1
    assert result["invalid_rate"] == 0.01
    assert len(result["issue_counts"]) == 3


def test_multiple_invalid_records(batch):

    batch.loc[0, "Contract"] = "Invalid"
    batch.loc[1, "MonthlyCharges"] = -50.0

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 2
    assert result["valid_rows"] == 98
    assert result["invalid_rate"] == 0.02


def test_critical_quality_scenario(batch):

    batch.loc[0, "MonthlyCharges"] = -50.0
    batch.loc[1, "Contract"] = "Invalid"

    batch.loc[2, "customerID"] = (
        batch.loc[3, "customerID"]
    )

    batch.loc[4, "Churn"] = "Unknown"

    result = assess_raw_data_quality(batch)

    assert result["invalid_rows"] == 5
    assert result["valid_rows"] == 95
    assert result["invalid_rate"] == 0.05
    assert result["status"] == "CRITICAL"

    assert result["invalid_row_positions"] == [
        0, 1, 2, 3, 4
    ]


def test_invalid_positions_not_index_labels(batch):

    batch.index = range(1000, 1100)

    batch.loc[1000, "Contract"] = "Invalid"

    result = assess_raw_data_quality(batch)

    assert result["invalid_row_positions"] == [0]


# ============================================================
# EVIDENTLY REPORT TESTS
# ============================================================

def test_evidently_quality_report(
    reference,
    batch,
):

    result = generate_evidently_quality_report(
        reference,
        batch,
    )

    output = result.dict()

    assert "metrics" in output
    assert len(output["metrics"]) > 0


def test_evidently_rejects_invalid_current(
    reference,
    batch,
):

    batch.loc[0, "Contract"] = "Invalid"

    with pytest.raises(
        ValueError,
        match="Invalid raw records",
    ):

        generate_evidently_quality_report(
            reference,
            batch,
        )


def test_evidently_rejects_invalid_reference(
    reference,
    batch,
):

    reference.loc[0, "Contract"] = "Invalid"

    with pytest.raises(ValueError):

        generate_evidently_quality_report(
            reference,
            batch,
        )


# ============================================================
# REPORT EXPORT TESTS
# ============================================================

def test_json_report_export(tmp_path):

    path = tmp_path / "nested" / "summary.json"

    data = {
        "status": "PASS",
        "invalid_rows": 0,
    }

    write_json_report(
        data,
        path,
    )

    assert path.exists()

    loaded = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert loaded == data


def test_json_rejects_nan(tmp_path):

    with pytest.raises(ValueError):

        write_json_report(
            {"value": float("nan")},
            tmp_path / "invalid.json",
        )


def test_complete_quality_report_export(
    reference,
    batch,
    tmp_path,
):

    summary = run_data_quality_monitoring(
        reference,
        batch,
        reports_dir=tmp_path,
    )

    assert summary["overall_status"] == "PASS"

    assert (
        summary["evidently_report_generated"]
        is True
    )

    assert summary["evidently_metric_count"] > 0

    expected_files = [
        "data_quality_report.html",
        "data_quality_report.json",
        "data_quality_summary.json",
    ]

    for filename in expected_files:

        path = tmp_path / filename

        assert path.exists()
        assert path.stat().st_size > 0


def test_invalid_data_skips_evidently(
    reference,
    batch,
    tmp_path,
):

    batch.loc[0, "Contract"] = "Invalid"

    summary = run_data_quality_monitoring(
        reference,
        batch,
        reports_dir=tmp_path,
    )

    assert summary["overall_status"] == "WARNING"

    assert (
        summary["evidently_report_generated"]
        is False
    )

    assert summary["evidently_skip_reason"]

    assert (
        tmp_path / "data_quality_summary.json"
    ).exists()

    assert not (
        tmp_path / "data_quality_report.html"
    ).exists()


def test_insufficient_data_skips_evidently(
    reference,
    batch,
    tmp_path,
):

    summary = run_data_quality_monitoring(
        reference,
        batch.head(10),
        reports_dir=tmp_path,
    )

    assert (
        summary["evidently_report_generated"]
        is False
    )

    assert (
        summary["evidently_skip_reason"]
        == "Insufficient monitoring records."
    )


def test_stale_reports_removed(
    reference,
    batch,
    tmp_path,
):

    html_path = (
        tmp_path / "data_quality_report.html"
    )

    json_path = (
        tmp_path / "data_quality_report.json"
    )

    html_path.write_text(
        "Old report",
        encoding="utf-8",
    )

    json_path.write_text(
        "{}",
        encoding="utf-8",
    )

    batch.loc[0, "Contract"] = "Invalid"

    run_data_quality_monitoring(
        reference,
        batch,
        reports_dir=tmp_path,
    )

    assert not html_path.exists()
    assert not json_path.exists()


def test_exported_summary_matches_result(
    reference,
    batch,
    tmp_path,
):

    batch.loc[0, "Contract"] = "Invalid"

    summary = run_data_quality_monitoring(
        reference,
        batch,
        reports_dir=tmp_path,
    )

    path = (
        tmp_path / "data_quality_summary.json"
    )

    exported = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert exported == summary
