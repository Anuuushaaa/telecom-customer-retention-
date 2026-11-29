
"""
Prediction and target drift monitoring.

Compares registered model predictions against the
original training reference population.

Target drift is evaluated only when actual labels
are available in both monitoring batches.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

from frontend.api_client import TelecomAPIClient

from src.monitoring_config import (
    DRIFT_REPORTS_DIR,
    DEFAULT_MONITORING_CONFIG,
)

from src.monitoring_data import (
    SUPPORTED_SCENARIOS,
    load_monitoring_partitions,
    select_monitoring_scenario,
    get_active_model_info,
    collect_monitoring_predictions,
)

from src.drift_monitoring import (
    DRIFT_COUNT_METRIC,
    VALUE_DRIFT_METRIC,
    determine_feature_drift,
    validate_metric_number,
    calculate_drift_status,
)

from src.data_quality_monitoring import (
    write_json_report,
)


PREDICTION_DRIFT_REPORTS_DIR = (
    DRIFT_REPORTS_DIR / "prediction_target"
)

PROBABILITY_COLUMNS = (
    "raw_churn_probability",
    "churn_probability",
)

PREDICTION_COLUMN = "prediction"

TARGET_COLUMN = "Churn"

PREDICTION_DRIFT_COLUMNS = (
    *PROBABILITY_COLUMNS,
    PREDICTION_COLUMN,
)

DRIFT_THRESHOLD = 0.1


# ============================================================
# MONITORING DATA VALIDATION
# ============================================================

def validate_prediction_data(
    dataframe,
    config=DEFAULT_MONITORING_CONFIG,
):

    if not isinstance(dataframe, pd.DataFrame):

        raise TypeError(
            "Expected a pandas DataFrame."
        )

    if dataframe.columns.duplicated().any():

        raise ValueError(
            "Duplicate monitoring columns."
        )

    if len(dataframe) < config.minimum_monitoring_rows:

        raise ValueError(
            "Insufficient monitoring records."
        )

    required_columns = {
        "customerID",
        *PREDICTION_DRIFT_COLUMNS,
    }

    missing_columns = (
        required_columns - set(dataframe.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    customer_ids = dataframe["customerID"]

    if (
        customer_ids.isna().any()
        or customer_ids.astype(str).str.strip().eq("").any()
        or customer_ids.astype(str).str.strip().duplicated().any()
    ):

        raise ValueError(
            "Invalid or duplicate customer IDs."
        )

    validated = dataframe.copy()

    for column in PROBABILITY_COLUMNS:

        values = pd.to_numeric(
            validated[column],
            errors="coerce",
        )

        if (
            not np.isfinite(values.to_numpy(dtype=float)).all()
            or not values.between(0, 1).all()
        ):

            raise ValueError(
                f"Invalid probabilities: {column}"
            )

        validated[column] = values.astype(float)

    binary_columns = [PREDICTION_COLUMN]

    if TARGET_COLUMN in validated.columns:

        binary_columns.append(TARGET_COLUMN)

    for column in binary_columns:

        values = pd.to_numeric(
            validated[column],
            errors="coerce",
        )

        if not values.isin([0, 1]).all():

            raise ValueError(
                f"Invalid binary labels: {column}"
            )

        validated[column] = values.astype(int)

    return validated


# ============================================================
# MODEL CONSISTENCY
# ============================================================

def validate_model_consistency(
    reference_batch,
    current_batch,
):

    if reference_batch.model_info != current_batch.model_info:

        raise ValueError(
            "Reference and current model metadata disagree."
        )

    model_info = reference_batch.model_info

    required_fields = {
        "registered_model_name",
        "model_alias",
        "model_version",
        "model_name",
        "calibration_method",
        "classification_threshold",
        "run_id",
    }

    missing_fields = (
        required_fields - set(model_info)
    )

    if missing_fields:

        raise ValueError(
            f"Missing model metadata: {sorted(missing_fields)}"
        )

    threshold = validate_metric_number(
        model_info["classification_threshold"],
        "classification_threshold",
    )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    for batch in (reference_batch, current_batch):

        data = batch.data

        expected = (
            data["churn_probability"] >= threshold
        ).astype(int)

        if not np.array_equal(
            expected.to_numpy(),
            data["prediction"].to_numpy(),
        ):

            raise ValueError(
                "Predictions disagree with model threshold."
            )

        metadata_columns = {
            "model_name": model_info["model_name"],
            "calibration_method": model_info["calibration_method"],
            "model_version": model_info["model_version"],
            "model_run_id": model_info["run_id"],
        }

        for column, expected_value in metadata_columns.items():

            if column not in data.columns:

                raise ValueError(
                    f"Missing prediction metadata: {column}"
                )

            if not data[column].astype(str).eq(
                str(expected_value)
            ).all():

                raise ValueError(
                    f"Inconsistent prediction metadata: {column}"
                )

        if "classification_threshold" not in data.columns:

            raise ValueError(
                "Missing prediction threshold."
            )

        thresholds = pd.to_numeric(
            data["classification_threshold"],
            errors="coerce",
        )

        if not np.isclose(
            thresholds.to_numpy(dtype=float),
            threshold,
            rtol=0,
            atol=1e-12,
        ).all():

            raise ValueError(
                "Inconsistent classification thresholds."
            )

    return model_info


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def calculate_prediction_statistics(
    dataframe,
):

    statistics = {
        "total_rows": len(dataframe),
        "mean_raw_churn_probability": float(
            dataframe["raw_churn_probability"].mean()
        ),
        "mean_churn_probability": float(
            dataframe["churn_probability"].mean()
        ),
        "median_churn_probability": float(
            dataframe["churn_probability"].median()
        ),
        "predicted_churn_count": int(
            dataframe[PREDICTION_COLUMN].sum()
        ),
        "predicted_churn_rate": float(
            dataframe[PREDICTION_COLUMN].mean()
        ),
        "actual_churn_count": None,
        "actual_churn_rate": None,
        "labels_available": (
            TARGET_COLUMN in dataframe.columns
        ),
    }

    if statistics["labels_available"]:

        statistics["actual_churn_count"] = int(
            dataframe[TARGET_COLUMN].sum()
        )

        statistics["actual_churn_rate"] = float(
            dataframe[TARGET_COLUMN].mean()
        )

    return statistics


# ============================================================
# EVIDENTLY REPORT GENERATION
# ============================================================

def generate_prediction_drift_report(
    reference_data,
    current_data,
    config=DEFAULT_MONITORING_CONFIG,
):

    reference = validate_prediction_data(
        reference_data,
        config=config,
    )

    current = validate_prediction_data(
        current_data,
        config=config,
    )

    numerical_columns = list(
        PROBABILITY_COLUMNS
    )

    categorical_columns = [
        PREDICTION_COLUMN
    ]

    target_available = (
        TARGET_COLUMN in reference.columns
        and TARGET_COLUMN in current.columns
    )

    if target_available:

        categorical_columns.append(
            TARGET_COLUMN
        )

    columns = (
        numerical_columns
        + categorical_columns
    )

    reference = reference[columns].copy()
    current = current[columns].copy()

    for column in categorical_columns:

        reference[column] = (
            reference[column].astype(str)
        )

        current[column] = (
            current[column].astype(str)
        )

    definition = DataDefinition(
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
    )

    reference_dataset = Dataset.from_pandas(
        reference,
        data_definition=definition,
    )

    current_dataset = Dataset.from_pandas(
        current,
        data_definition=definition,
    )

    report = Report([
        DataDriftPreset(
            drift_share=config.drift_critical,
            num_method="wasserstein",
            cat_method="jensenshannon",
            num_threshold=DRIFT_THRESHOLD,
            cat_threshold=DRIFT_THRESHOLD,
        )
    ])

    result = report.run(
        current_data=current_dataset,
        reference_data=reference_dataset,
    )

    return result, columns


# ============================================================
# METRIC PARSING
# ============================================================

def extract_prediction_drift_details(
    report_output,
    expected_columns,
):

    metrics = report_output.get("metrics")

    if not isinstance(metrics, list):

        raise ValueError(
            "Missing Evidently metrics."
        )

    details = []

    seen_columns = set()

    aggregate_metrics = []

    for metric in metrics:

        metric_config = metric.get(
            "config", {}
        )

        metric_type = metric_config.get(
            "type"
        )

        if metric_type == DRIFT_COUNT_METRIC:

            aggregate_metrics.append(metric)

            continue

        if metric_type != VALUE_DRIFT_METRIC:

            continue

        column = metric_config.get("column")

        if column not in expected_columns:

            raise ValueError(
                f"Unexpected drift column: {column}"
            )

        if column in seen_columns:

            raise ValueError(
                f"Duplicate drift column: {column}"
            )

        seen_columns.add(column)

        score = validate_metric_number(
            metric.get("value"),
            f"{column} score",
        )

        threshold = validate_metric_number(
            metric_config.get("threshold"),
            f"{column} threshold",
        )

        method = metric_config.get("method")

        drift_detected = determine_feature_drift(
            score=score,
            threshold=threshold,
            method=method,
        )

        details.append({
            "distribution": column,
            "distribution_type": (
                "target"
                if column == TARGET_COLUMN
                else "prediction"
            ),
            "statistical_method": method,
            "drift_score": score,
            "drift_threshold": threshold,
            "drift_detected": drift_detected,
            "status": (
                "DRIFTED"
                if drift_detected
                else "STABLE"
            ),
        })

    if seen_columns != set(expected_columns):

        raise ValueError(
            "Missing prediction drift metrics."
        )

    if len(aggregate_metrics) != 1:

        raise ValueError(
            "Expected one aggregate drift metric."
        )

    aggregate_value = aggregate_metrics[0].get(
        "value"
    )

    if not isinstance(aggregate_value, dict):

        raise ValueError(
            "Invalid aggregate drift metric."
        )

    aggregate_count = validate_metric_number(
        aggregate_value.get("count"),
        "aggregate_count",
    )

    aggregate_share = validate_metric_number(
        aggregate_value.get("share"),
        "aggregate_share",
    )

    dataframe = pd.DataFrame(details)

    dataframe = (
        dataframe
        .set_index("distribution")
        .loc[list(expected_columns)]
        .reset_index()
    )

    calculated_count = int(
        dataframe["drift_detected"].sum()
    )

    calculated_share = (
        calculated_count / len(dataframe)
    )

    if aggregate_count != calculated_count:

        raise ValueError(
            "Aggregate drift count mismatch."
        )

    if not math.isclose(
        aggregate_share,
        calculated_share,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):

        raise ValueError(
            "Aggregate drift share mismatch."
        )

    return dataframe


# ============================================================
# SUMMARY GENERATION
# ============================================================

def summarize_prediction_drift(
    reference_data,
    current_data,
    details,
    model_info,
    scenario,
    config=DEFAULT_MONITORING_CONFIG,
):

    reference_stats = (
        calculate_prediction_statistics(
            reference_data
        )
    )

    current_stats = (
        calculate_prediction_statistics(
            current_data
        )
    )

    prediction_details = details.loc[
        details["distribution_type"].eq(
            "prediction"
        )
    ]

    target_details = details.loc[
        details["distribution_type"].eq(
            "target"
        )
    ]

    if len(prediction_details) != 3:

        raise ValueError(
            "Expected three prediction distributions."
        )

    prediction_count = int(
        prediction_details["drift_detected"].sum()
    )

    prediction_share = (
        prediction_count / len(prediction_details)
    )

    target_available = (
        len(target_details) == 1
    )

    target_drift_detected = None

    target_status = "NOT_AVAILABLE"

    actual_churn_rate_change = None

    if target_available:

        target_drift_detected = bool(
            target_details.iloc[0]["drift_detected"]
        )

        target_status = (
            "DRIFTED"
            if target_drift_detected
            else "STABLE"
        )

        actual_churn_rate_change = (
            current_stats["actual_churn_rate"]
            - reference_stats["actual_churn_rate"]
        )

    total_drift_count = int(
        details["drift_detected"].sum()
    )

    total_drift_share = (
        total_drift_count / len(details)
    )

    return {
        "scenario": scenario,
        "monitoring_mode": (
            "simulated_batch_monitoring"
        ),
        "reference_partition": "train",
        "current_partition": "validation",
        "model_info": model_info,
        "reference_statistics": reference_stats,
        "current_statistics": current_stats,
        "mean_probability_change": (
            current_stats["mean_churn_probability"]
            - reference_stats["mean_churn_probability"]
        ),
        "predicted_churn_rate_change": (
            current_stats["predicted_churn_rate"]
            - reference_stats["predicted_churn_rate"]
        ),
        "actual_churn_rate_change": (
            actual_churn_rate_change
        ),
        "prediction_distribution_count": 3,
        "prediction_drift_count": prediction_count,
        "prediction_drift_share": prediction_share,
        "prediction_status": calculate_drift_status(
            prediction_share,
            config=config,
        ),
        "target_available": target_available,
        "target_drift_detected": target_drift_detected,
        "target_status": target_status,
        "total_distributions": len(details),
        "total_drift_count": total_drift_count,
        "total_drift_share": total_drift_share,
        "overall_distribution_status": (
            calculate_drift_status(
                total_drift_share,
                config=config,
            )
        ),
        "drifted_distributions": (
            details.loc[
                details["drift_detected"],
                "distribution",
            ].tolist()
        ),
    }


# ============================================================
# SINGLE-SCENARIO MONITORING
# ============================================================

def run_prediction_drift_monitoring(
    reference_batch,
    current_batch,
    scenario="baseline",
    reports_dir=PREDICTION_DRIFT_REPORTS_DIR,
    config=DEFAULT_MONITORING_CONFIG,
):

    if scenario not in SUPPORTED_SCENARIOS:

        raise ValueError(
            f"Unsupported monitoring scenario: {scenario}"
        )

    reference = validate_prediction_data(
        reference_batch.data,
        config=config,
    )

    current = validate_prediction_data(
        current_batch.data,
        config=config,
    )

    model_info = validate_model_consistency(
        reference_batch,
        current_batch,
    )

    result, columns = (
        generate_prediction_drift_report(
            reference,
            current,
            config=config,
        )
    )

    details = extract_prediction_drift_details(
        result.dict(),
        expected_columns=columns,
    )

    summary = summarize_prediction_drift(
        reference_data=reference,
        current_data=current,
        details=details,
        model_info=model_info,
        scenario=scenario,
        config=config,
    )

    scenario_dir = (
        Path(reports_dir) / scenario
    )

    scenario_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.save_html(
        str(
            scenario_dir
            / "prediction_drift_report.html"
        )
    )

    (
        scenario_dir
        / "prediction_drift_report.json"
    ).write_text(
        result.json(),
        encoding="utf-8",
    )

    details.to_csv(
        scenario_dir
        / "prediction_drift_details.csv",
        index=False,
    )

    write_json_report(
        summary,
        scenario_dir
        / "prediction_drift_summary.json",
    )

    return summary, details


# ============================================================
# MULTI-SCENARIO MONITORING
# ============================================================

def run_all_prediction_drift_scenarios(
    reports_dir=PREDICTION_DRIFT_REPORTS_DIR,
    client=None,
    config=DEFAULT_MONITORING_CONFIG,
    *,
    partitions=None,
    reference_batch=None,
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

    if reference_batch is None:
        reference_batch = collect_monitoring_predictions(
            raw=partitions.reference,
            client=client,
            model_info=model_info,
            scenario="training_reference",
            config=config,
        )
    elif reference_batch.model_info != model_info:
        raise ValueError("Supplied batch model metadata mismatch.")

    from src.model_performance_monitoring import select_scenario_predictions

    if baseline_batch is not None and baseline_batch.model_info != model_info:
        raise ValueError("Supplied baseline model metadata mismatch.")

    summaries = []

    all_details = []

    for scenario in SUPPORTED_SCENARIOS:

        current_raw = select_monitoring_scenario(
            partitions.validation,
            scenario=scenario,
            config=config,
        )

        if baseline_batch is None:
            current_batch = collect_monitoring_predictions(
                raw=current_raw,
                client=client,
                model_info=model_info,
                scenario=scenario,
                config=config,
            )
        else:
            current_batch = select_scenario_predictions(baseline_batch, current_raw, scenario)

        summary, details = (
            run_prediction_drift_monitoring(
                reference_batch=reference_batch,
                current_batch=current_batch,
                scenario=scenario,
                reports_dir=reports_dir,
                config=config,
            )
        )

        summary["dataset_sha256"] = (
            partitions.dataset_sha256
        )

        write_json_report(
            summary,
            reports_dir
            / scenario
            / "prediction_drift_summary.json",
        )

        summaries.append(summary)

        scenario_details = details.copy()

        scenario_details.insert(
            0,
            "scenario",
            scenario,
        )

        all_details.append(
            scenario_details
        )

    if get_active_model_info(client) != model_info:

        raise ValueError(
            "Active model changed during monitoring."
        )

    comparison = pd.DataFrame([
        {
            "scenario": summary["scenario"],
            "reference_rows": (
                summary["reference_statistics"]["total_rows"]
            ),
            "current_rows": (
                summary["current_statistics"]["total_rows"]
            ),
            "mean_churn_probability": (
                summary["current_statistics"]["mean_churn_probability"]
            ),
            "predicted_churn_rate": (
                summary["current_statistics"]["predicted_churn_rate"]
            ),
            "actual_churn_rate": (
                summary["current_statistics"]["actual_churn_rate"]
            ),
            "prediction_drift_count": (
                summary["prediction_drift_count"]
            ),
            "prediction_status": (
                summary["prediction_status"]
            ),
            "target_status": (
                summary["target_status"]
            ),
            "total_distributions": (
                summary["total_distributions"]
            ),
            "total_drift_count": (
                summary["total_drift_count"]
            ),
            "total_drift_share": (
                summary["total_drift_share"]
            ),
            "overall_status": (
                summary["overall_distribution_status"]
            ),
        }
        for summary in summaries
    ])

    comparison.to_csv(
        reports_dir
        / "prediction_drift_scenario_comparison.csv",
        index=False,
    )

    combined_details = pd.concat(
        all_details,
        ignore_index=True,
    )

    combined_details.to_csv(
        reports_dir
        / "all_prediction_drift_details.csv",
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
            "model_info": model_info,
            "scenario_count": len(summaries),
            "scenarios": summaries,
        },
        reports_dir
        / "prediction_drift_monitoring_summary.json",
    )

    return comparison, combined_details


# ============================================================
# COMMAND-LINE EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("PREDICTION AND TARGET DRIFT MONITORING")
    print("=" * 65)

    comparison, details = (
        run_all_prediction_drift_scenarios()
    )

    display_columns = [
        "scenario",
        "current_rows",
        "prediction_drift_count",
        "prediction_status",
        "target_status",
        "total_drift_count",
        "overall_status",
    ]

    print("\nScenario comparison:")

    print(
        comparison[display_columns]
        .to_string(index=False)
    )

    print("\nChurn distribution statistics:")

    statistics_columns = [
        "scenario",
        "mean_churn_probability",
        "predicted_churn_rate",
        "actual_churn_rate",
    ]

    print(
        comparison[statistics_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nDistribution drift details:")

    detail_columns = [
        "scenario",
        "distribution",
        "drift_score",
        "drift_threshold",
        "status",
    ]

    print(
        details[detail_columns]
        .round(6)
        .to_string(index=False)
    )

    print(
        "\nTotal distribution evaluations:",
        len(details),
    )

    print(
        "Reports directory:",
        PREDICTION_DRIFT_REPORTS_DIR,
    )

    print(
        "\nPrediction and target drift monitoring completed."
    )


if __name__ == "__main__":

    main()
