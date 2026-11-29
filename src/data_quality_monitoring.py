
"""
Data quality monitoring for Telecom Customer Retention.

Combines telecom-specific raw data validation with
Evidently statistical data quality reports.

Invalid records are measured before preprocessing.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pydantic import ValidationError

from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataSummaryPreset

from api.schemas import CustomerInput

from src.monitoring_config import (
    DATA_QUALITY_REPORTS_DIR,
    DEFAULT_MONITORING_CONFIG,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    MONITORING_FEATURES,
)

from src.monitoring_data import (
    load_monitoring_partitions,
    prepare_monitoring_features,
)


REQUIRED_COLUMNS = tuple(
    CustomerInput.model_fields
)


# ============================================================
# QUALITY STATUS
# ============================================================

def calculate_quality_status(
    invalid_rate,
    config=DEFAULT_MONITORING_CONFIG,
):

    if (
        isinstance(invalid_rate, bool)
        or not np.isfinite(invalid_rate)
        or not 0 <= invalid_rate <= 1
    ):

        raise ValueError(
            "Invalid record rate must be between 0 and 1."
        )

    if invalid_rate >= config.invalid_records_critical:

        return "CRITICAL"

    if invalid_rate > config.invalid_records_warning:

        return "WARNING"

    return "PASS"


# ============================================================
# MISSING VALUE DETECTION
# ============================================================

def get_missing_mask(series):

    return (
        series.isna()
        | series.astype(str).str.strip().eq("")
    )


def calculate_missing_values(dataframe):

    results = {}

    for column in dataframe.columns:

        missing = get_missing_mask(
            dataframe[column]
        )

        count = int(missing.sum())

        results[column] = {
            "missing_count": count,
            "missing_rate": (
                count / len(dataframe)
                if len(dataframe)
                else 0.0
            ),
        }

    return results


# ============================================================
# RAW DATA QUALITY
# ============================================================

def assess_raw_data_quality(
    dataframe,
    config=DEFAULT_MONITORING_CONFIG,
):

    if not isinstance(dataframe, pd.DataFrame):

        raise TypeError(
            "Expected a pandas DataFrame."
        )

    total_rows = len(dataframe)

    labels_available = (
        "Churn" in dataframe.columns
    )

    missing_columns = sorted(
        set(REQUIRED_COLUMNS)
        - set(dataframe.columns)
    )

    duplicate_columns = (
        dataframe.columns[
            dataframe.columns.duplicated()
        ]
        .astype(str)
        .tolist()
    )

    structural_errors = []

    if total_rows == 0:

        structural_errors.append(
            "Dataset contains no records."
        )

    if missing_columns:

        structural_errors.append(
            "Required columns are missing."
        )

    if duplicate_columns:

        structural_errors.append(
            "Duplicate column names detected."
        )

    if structural_errors:

        return {
            "status": "CRITICAL",
            "total_rows": total_rows,
            "valid_rows": 0,
            "invalid_rows": total_rows,
            "invalid_rate": (
                1.0 if total_rows else None
            ),
            "labels_available": labels_available,
            "missing_columns": missing_columns,
            "duplicate_columns": duplicate_columns,
            "structural_errors": structural_errors,
            "missing_values": {},
            "duplicate_customer_rows": None,
            "legitimate_blank_total_charges": None,
            "issue_counts": {},
            "invalid_row_positions": list(
                range(total_rows)
            ),
        }

    working = dataframe.reset_index(
        drop=True
    ).copy()

    missing_values = calculate_missing_values(
        working
    )

    invalid_positions = set()

    issue_counts = {}

    def record_issue(issue, position):

        issue_counts[issue] = (
            issue_counts.get(issue, 0) + 1
        )

        invalid_positions.add(position)

    # --------------------------------------------------------
    # DUPLICATE CUSTOMER IDENTIFIERS
    # --------------------------------------------------------

    normalized_ids = (
        working["customerID"]
        .astype(str)
        .str.strip()
    )

    duplicate_ids = (
        normalized_ids.duplicated(keep=False)
        & ~get_missing_mask(
            working["customerID"]
        )
    )

    duplicate_customer_rows = int(
        duplicate_ids.sum()
    )

    for position in np.flatnonzero(
        duplicate_ids.to_numpy()
    ):

        record_issue(
            "duplicate_customer_id",
            int(position),
        )

    # --------------------------------------------------------
    # LEGITIMATE BLANK TOTAL CHARGES
    # --------------------------------------------------------

    tenure = pd.to_numeric(
        working["tenure"],
        errors="coerce",
    )

    blank_total_charges = get_missing_mask(
        working["TotalCharges"]
    )

    legitimate_blank = (
        blank_total_charges
        & tenure.eq(0)
    )

    legitimate_blank_count = int(
        legitimate_blank.sum()
    )

    # --------------------------------------------------------
    # CUSTOMER SCHEMA VALIDATION
    # --------------------------------------------------------

    records = working[
        list(REQUIRED_COLUMNS)
    ].to_dict(orient="records")

    for position, record in enumerate(records):

        # Normalize legitimate missing charge values
        # to the representation accepted by the API.

        if legitimate_blank.iloc[position]:

            record["TotalCharges"] = ""

        try:

            CustomerInput.model_validate(
                record
            )

        except ValidationError as error:

            row_issues = set()

            for issue in error.errors():

                field = ".".join(
                    str(part)
                    for part in issue["loc"]
                )

                issue_type = issue["type"]

                row_issues.add(
                    f"{field}:{issue_type}"
                )

            for issue in row_issues:

                record_issue(
                    issue,
                    position,
                )

    # --------------------------------------------------------
    # OPTIONAL TARGET VALIDATION
    # --------------------------------------------------------

    if labels_available:

        invalid_target = ~working[
            "Churn"
        ].isin(["Yes", "No"])

        for position in np.flatnonzero(
            invalid_target.to_numpy()
        ):

            record_issue(
                "invalid_target_label",
                int(position),
            )

    # --------------------------------------------------------
    # QUALITY SUMMARY
    # --------------------------------------------------------

    invalid_rows = len(invalid_positions)

    valid_rows = total_rows - invalid_rows

    invalid_rate = invalid_rows / total_rows

    status = calculate_quality_status(
        invalid_rate,
        config=config,
    )

    return {
        "status": status,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "invalid_rate": invalid_rate,
        "labels_available": labels_available,
        "missing_columns": missing_columns,
        "duplicate_columns": duplicate_columns,
        "structural_errors": structural_errors,
        "missing_values": missing_values,
        "duplicate_customer_rows": (
            duplicate_customer_rows
        ),
        "legitimate_blank_total_charges": (
            legitimate_blank_count
        ),
        "issue_counts": dict(
            sorted(issue_counts.items())
        ),
        "invalid_row_positions": sorted(
            invalid_positions
        ),
    }


# ============================================================
# EVIDENTLY DATA QUALITY REPORT
# ============================================================

def generate_evidently_quality_report(
    reference_raw,
    current_raw,
    config=DEFAULT_MONITORING_CONFIG,
):

    reference_quality = assess_raw_data_quality(
        reference_raw,
        config=config,
    )

    current_quality = assess_raw_data_quality(
        current_raw,
        config=config,
    )

    if (
        reference_quality["structural_errors"]
        or current_quality["structural_errors"]
        or reference_quality["invalid_rows"] > 0
        or current_quality["invalid_rows"] > 0
    ):

        raise ValueError(
            "Invalid raw records detected. "
            "Evidently feature reporting requires "
            "validated customer records."
        )

    reference = prepare_monitoring_features(
        reference_raw,
        config=config,
    )

    current = prepare_monitoring_features(
        current_raw,
        config=config,
    )

    definition = DataDefinition(
        numerical_columns=list(
            NUMERICAL_FEATURES
        ),
        categorical_columns=list(
            CATEGORICAL_FEATURES
        ),
    )

    reference_dataset = Dataset.from_pandas(
        reference[list(MONITORING_FEATURES)],
        data_definition=definition,
    )

    current_dataset = Dataset.from_pandas(
        current[list(MONITORING_FEATURES)],
        data_definition=definition,
    )

    report = Report([
        DataSummaryPreset()
    ])

    result = report.run(
        current_data=current_dataset,
        reference_data=reference_dataset,
    )

    return result


# ============================================================
# REPORT EXPORT
# ============================================================

def write_json_report(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def run_data_quality_monitoring(
    reference_raw,
    current_raw,
    reports_dir=DATA_QUALITY_REPORTS_DIR,
    config=DEFAULT_MONITORING_CONFIG,
):

    reports_dir = Path(reports_dir)

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    reference_quality = assess_raw_data_quality(
        reference_raw,
        config=config,
    )

    current_quality = assess_raw_data_quality(
        current_raw,
        config=config,
    )

    status_order = {
        "PASS": 0,
        "WARNING": 1,
        "CRITICAL": 2,
    }

    overall_status = max(
        [
            reference_quality["status"],
            current_quality["status"],
        ],
        key=status_order.get,
    )

    summary = {
        "overall_status": overall_status,
        "reference": reference_quality,
        "current": current_quality,
        "evidently_report_generated": False,
        "evidently_skip_reason": None,
        "evidently_metric_count": None,
    }

    # Remove previous reports to prevent stale
    # statistical reports being mistaken for current results.

    html_path = (
        reports_dir / "data_quality_report.html"
    )

    json_path = (
        reports_dir / "data_quality_report.json"
    )

    summary_path = (
        reports_dir / "data_quality_summary.json"
    )

    for path in (
        html_path,
        json_path,
        summary_path,
    ):

        path.unlink(missing_ok=True)

    valid_inputs = (
        not reference_quality["structural_errors"]
        and not current_quality["structural_errors"]
        and reference_quality["invalid_rows"] == 0
        and current_quality["invalid_rows"] == 0
    )

    sufficient_rows = (
        len(reference_raw)
        >= config.minimum_monitoring_rows
        and len(current_raw)
        >= config.minimum_monitoring_rows
    )

    if not valid_inputs:

        summary["evidently_skip_reason"] = (
            "Invalid raw records detected."
        )

    elif not sufficient_rows:

        summary["evidently_skip_reason"] = (
            "Insufficient monitoring records."
        )

    else:

        result = generate_evidently_quality_report(
            reference_raw,
            current_raw,
            config=config,
        )

        result.save_html(
            str(html_path)
        )

        json_path.write_text(
            result.json(),
            encoding="utf-8",
        )

        summary["evidently_report_generated"] = True

        summary["evidently_metric_count"] = len(
            result.dict().get("metrics", [])
        )

    write_json_report(
        summary,
        summary_path,
    )

    return summary


# ============================================================
# COMMAND-LINE EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("DATA QUALITY MONITORING")
    print("=" * 65)

    partitions = load_monitoring_partitions()

    summary = run_data_quality_monitoring(
        reference_raw=partitions.reference,
        current_raw=partitions.validation,
    )

    for partition in ("reference", "current"):

        quality = summary[partition]

        print(f"\n{partition.upper()} DATA")

        print(
            "Total records:",
            quality["total_rows"],
        )

        print(
            "Valid records:",
            quality["valid_rows"],
        )

        print(
            "Invalid records:",
            quality["invalid_rows"],
        )

        print(
            "Invalid rate:",
            quality["invalid_rate"],
        )

        print(
            "Duplicate customer rows:",
            quality["duplicate_customer_rows"],
        )

        print(
            "Legitimate blank TotalCharges:",
            quality["legitimate_blank_total_charges"],
        )

        print(
            "Quality status:",
            quality["status"],
        )

    print(
        "\nOverall quality status:",
        summary["overall_status"],
    )

    print(
        "Evidently report generated:",
        summary["evidently_report_generated"],
    )

    print(
        "Evidently metrics:",
        summary["evidently_metric_count"],
    )

    print(
        "Reports directory:",
        DATA_QUALITY_REPORTS_DIR,
    )

    print("\nData quality monitoring completed.")


if __name__ == "__main__":

    main()
