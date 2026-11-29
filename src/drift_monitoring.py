
"""
Feature drift monitoring for Telecom Customer Retention.

Uses Evidently to compare monitoring feature distributions
against the original training reference population.

Monitoring scenarios are simulated population shifts,
not observed temporal production drift.
"""

import json
import math
from pathlib import Path
from numbers import Real

import pandas as pd

from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

from src.monitoring_config import (
    DRIFT_REPORTS_DIR,
    DEFAULT_MONITORING_CONFIG,
    MONITORING_FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)

from src.monitoring_data import (
    SUPPORTED_SCENARIOS,
    load_monitoring_partitions,
    prepare_monitoring_features,
    select_monitoring_scenario,
)

from src.data_quality_monitoring import (
    assess_raw_data_quality,
    write_json_report,
)


DRIFT_COUNT_METRIC = (
    "evidently:metric_v2:DriftedColumnsCount"
)

VALUE_DRIFT_METRIC = (
    "evidently:metric_v2:ValueDrift"
)

SUPPORTED_DISTANCE_METHODS = {
    "Wasserstein distance (normed)",
    "Jensen-Shannon distance",
    "wasserstein",
    "jensenshannon",
}


# ============================================================
# DRIFT STATUS
# ============================================================

def calculate_drift_status(
    drift_share,
    config=DEFAULT_MONITORING_CONFIG,
):

    if (
        isinstance(drift_share, bool)
        or not isinstance(drift_share, Real)
        or not math.isfinite(drift_share)
        or not 0 <= drift_share <= 1
    ):

        raise ValueError(
            "Drift share must be between 0 and 1."
        )

    if drift_share >= config.drift_critical:

        return "CRITICAL"

    if drift_share >= config.drift_warning:

        return "WARNING"

    return "PASS"


# ============================================================
# METRIC VALIDATION
# ============================================================

def validate_metric_number(
    value,
    field_name,
):

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):

        raise ValueError(
            f"Invalid numerical metric: {field_name}"
        )

    return float(value)


def determine_feature_drift(
    score,
    threshold,
    method,
):

    score = validate_metric_number(
        score,
        "drift_score",
    )

    threshold = validate_metric_number(
        threshold,
        "drift_threshold",
    )

    if score < 0:

        raise ValueError(
            "Drift score cannot be negative."
        )

    if threshold <= 0:

        raise ValueError(
            "Drift threshold must be positive."
        )

    if method not in SUPPORTED_DISTANCE_METHODS:

        raise ValueError(
            f"Unsupported drift method: {method}"
        )

    return score >= threshold


# ============================================================
# EVIDENTLY REPORT GENERATION
# ============================================================

def generate_feature_drift_report(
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

    for name, quality in (
        ("reference", reference_quality),
        ("current", current_quality),
    ):

        if (
            quality["structural_errors"]
            or quality["invalid_rows"] > 0
        ):

            raise ValueError(
                f"Invalid {name} monitoring records."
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
        DataDriftPreset(
            drift_share=config.drift_critical,
            num_method="wasserstein",
            cat_method="jensenshannon",
            num_threshold=0.1,
            cat_threshold=0.1,
        )
    ])

    result = report.run(
        current_data=current_dataset,
        reference_data=reference_dataset,
    )

    return result


# ============================================================
# FEATURE-LEVEL METRIC PARSING
# ============================================================

def extract_feature_drift_details(
    report_output,
):

    metrics = report_output.get("metrics")

    if not isinstance(metrics, list):

        raise ValueError(
            "Missing Evidently metrics."
        )

    details = []

    seen_features = set()

    for metric in metrics:

        metric_config = metric.get(
            "config", {}
        )

        if (
            metric_config.get("type")
            != VALUE_DRIFT_METRIC
        ):

            continue

        feature = metric_config.get("column")

        if feature not in MONITORING_FEATURES:

            raise ValueError(
                f"Unexpected monitoring feature: {feature}"
            )

        if feature in seen_features:

            raise ValueError(
                f"Duplicate drift metric: {feature}"
            )

        seen_features.add(feature)

        method = metric_config.get("method")

        score = validate_metric_number(
            metric.get("value"),
            f"{feature} score",
        )

        threshold = validate_metric_number(
            metric_config.get("threshold"),
            f"{feature} threshold",
        )

        drift_detected = determine_feature_drift(
            score=score,
            threshold=threshold,
            method=method,
        )

        feature_type = (
            "numerical"
            if feature in NUMERICAL_FEATURES
            else "categorical"
        )

        details.append({
            "feature": feature,
            "feature_type": feature_type,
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

    missing_features = (
        set(MONITORING_FEATURES)
        - seen_features
    )

    if missing_features:

        raise ValueError(
            "Missing feature drift metrics: "
            f"{sorted(missing_features)}"
        )

    dataframe = pd.DataFrame(details)

    dataframe = (
        dataframe
        .set_index("feature")
        .loc[list(MONITORING_FEATURES)]
        .reset_index()
    )

    return dataframe


# ============================================================
# AGGREGATE EVIDENTLY METRIC
# ============================================================

def extract_aggregate_drift(
    report_output,
):

    matching_metrics = [
        metric
        for metric in report_output.get(
            "metrics", []
        )
        if metric.get(
            "config", {}
        ).get("type") == DRIFT_COUNT_METRIC
    ]

    if len(matching_metrics) != 1:

        raise ValueError(
            "Expected exactly one aggregate drift metric."
        )

    metric = matching_metrics[0]

    value = metric.get("value")

    if not isinstance(value, dict):

        raise ValueError(
            "Invalid aggregate drift metric."
        )

    count = validate_metric_number(
        value.get("count"),
        "drifted_feature_count",
    )

    share = validate_metric_number(
        value.get("share"),
        "drifted_feature_share",
    )

    threshold = validate_metric_number(
        metric["config"].get("drift_share"),
        "aggregate_drift_threshold",
    )

    if (
        not count.is_integer()
        or not 0 <= count <= len(MONITORING_FEATURES)
    ):

        raise ValueError(
            "Invalid drifted feature count."
        )

    if not 0 <= share <= 1:

        raise ValueError(
            "Invalid drifted feature share."
        )

    if not 0 < threshold <= 1:

        raise ValueError(
            "Invalid aggregate drift threshold."
        )

    expected_share = (
        count / len(MONITORING_FEATURES)
    )

    if not math.isclose(
        share,
        expected_share,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):

        raise ValueError(
            "Aggregate drift count and share disagree."
        )

    return {
        "drifted_feature_count": int(count),
        "drifted_feature_share": share,
        "evidently_drift_threshold": threshold,
    }


# ============================================================
# DRIFT SUMMARY
# ============================================================

def summarize_feature_drift(
    details,
    aggregate,
    scenario,
    reference_rows,
    current_rows,
    config=DEFAULT_MONITORING_CONFIG,
):

    if len(details) != len(MONITORING_FEATURES):

        raise ValueError(
            "Unexpected monitoring feature count."
        )

    drifted = details.loc[
        details["drift_detected"]
    ]

    drift_count = len(drifted)

    drift_share = (
        drift_count / len(details)
    )

    if (
        drift_count
        != aggregate["drifted_feature_count"]
    ):

        raise ValueError(
            "Feature-level and aggregate "
            "drift counts disagree."
        )

    if not math.isclose(
        drift_share,
        aggregate["drifted_feature_share"],
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):

        raise ValueError(
            "Feature-level and aggregate "
            "drift shares disagree."
        )

    numerical_drift_count = int(
        drifted["feature_type"]
        .eq("numerical")
        .sum()
    )

    categorical_drift_count = int(
        drifted["feature_type"]
        .eq("categorical")
        .sum()
    )

    return {
        "scenario": scenario,
        "monitoring_mode": (
            "simulated_batch_monitoring"
        ),
        "reference_partition": "train",
        "current_partition": "validation",
        "reference_rows": int(reference_rows),
        "current_rows": int(current_rows),
        "total_features": len(details),
        "drifted_feature_count": drift_count,
        "stable_feature_count": (
            len(details) - drift_count
        ),
        "drifted_feature_share": drift_share,
        "drifted_feature_percentage": (
            drift_share * 100
        ),
        "numerical_drift_count": (
            numerical_drift_count
        ),
        "categorical_drift_count": (
            categorical_drift_count
        ),
        "warning_threshold": config.drift_warning,
        "critical_threshold": config.drift_critical,
        "evidently_drift_threshold": (
            aggregate["evidently_drift_threshold"]
        ),
        "status": calculate_drift_status(
            drift_share,
            config=config,
        ),
        "drifted_features": (
            drifted["feature"].tolist()
        ),
        "stable_features": (
            details.loc[
                ~details["drift_detected"],
                "feature",
            ].tolist()
        ),
    }


# ============================================================
# SINGLE-SCENARIO MONITORING
# ============================================================

def run_feature_drift_monitoring(
    reference_raw,
    current_raw,
    scenario="baseline",
    reports_dir=DRIFT_REPORTS_DIR,
    config=DEFAULT_MONITORING_CONFIG,
):

    if scenario not in SUPPORTED_SCENARIOS:

        raise ValueError(
            f"Unsupported monitoring scenario: {scenario}"
        )

    scenario_dir = (
        Path(reports_dir) / scenario
    )

    scenario_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result = generate_feature_drift_report(
        reference_raw,
        current_raw,
        config=config,
    )

    output = result.dict()

    details = extract_feature_drift_details(
        output
    )

    aggregate = extract_aggregate_drift(
        output
    )

    summary = summarize_feature_drift(
        details=details,
        aggregate=aggregate,
        scenario=scenario,
        reference_rows=len(reference_raw),
        current_rows=len(current_raw),
        config=config,
    )

    html_path = (
        scenario_dir / "feature_drift_report.html"
    )

    json_path = (
        scenario_dir / "feature_drift_report.json"
    )

    details_path = (
        scenario_dir / "feature_drift_details.csv"
    )

    summary_path = (
        scenario_dir / "feature_drift_summary.json"
    )

    result.save_html(
        str(html_path)
    )

    json_path.write_text(
        result.json(),
        encoding="utf-8",
    )

    details.to_csv(
        details_path,
        index=False,
    )

    write_json_report(
        summary,
        summary_path,
    )

    return summary, details


# ============================================================
# MULTI-SCENARIO MONITORING
# ============================================================

def run_all_drift_scenarios(
    reports_dir=DRIFT_REPORTS_DIR,
    config=DEFAULT_MONITORING_CONFIG,
    *,
    partitions=None,
):

    reports_dir = Path(reports_dir)

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if partitions is None:
        partitions = load_monitoring_partitions()

    summaries = []

    all_details = []

    for scenario in SUPPORTED_SCENARIOS:

        current_raw = select_monitoring_scenario(
            partitions.validation,
            scenario=scenario,
            config=config,
        )

        summary, details = (
            run_feature_drift_monitoring(
                reference_raw=partitions.reference,
                current_raw=current_raw,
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
            / "feature_drift_summary.json",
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

    comparison = pd.DataFrame([
        {
            "scenario": summary["scenario"],
            "reference_rows": summary["reference_rows"],
            "current_rows": summary["current_rows"],
            "total_features": summary["total_features"],
            "drifted_features": (
                summary["drifted_feature_count"]
            ),
            "stable_features": (
                summary["stable_feature_count"]
            ),
            "drift_share": (
                summary["drifted_feature_share"]
            ),
            "drift_percentage": (
                summary["drifted_feature_percentage"]
            ),
            "numerical_drift_count": (
                summary["numerical_drift_count"]
            ),
            "categorical_drift_count": (
                summary["categorical_drift_count"]
            ),
            "status": summary["status"],
        }
        for summary in summaries
    ])

    comparison.to_csv(
        reports_dir / "scenario_comparison.csv",
        index=False,
    )

    combined_details = pd.concat(
        all_details,
        ignore_index=True,
    )

    combined_details.to_csv(
        reports_dir / "all_feature_drift_details.csv",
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
            "scenario_count": len(summaries),
            "scenarios": summaries,
        },
        reports_dir / "drift_monitoring_summary.json",
    )

    return comparison, combined_details


# ============================================================
# COMMAND-LINE EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("FEATURE DRIFT MONITORING")
    print("=" * 65)

    comparison, details = (
        run_all_drift_scenarios()
    )

    display_columns = [
        "scenario",
        "current_rows",
        "drifted_features",
        "drift_percentage",
        "status",
    ]

    print("\nScenario comparison:")

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nDrifted features by scenario:")

    for scenario in SUPPORTED_SCENARIOS:

        drifted = details.loc[
            details["scenario"].eq(scenario)
            & details["drift_detected"],
            "feature",
        ].tolist()

        print(f"\n{scenario}:")

        if drifted:

            for feature in drifted:

                print(f"  - {feature}")

        else:

            print("  No feature drift detected.")

    print(
        "\nTotal feature-level evaluations:",
        len(details),
    )

    print(
        "Reports directory:",
        DRIFT_REPORTS_DIR,
    )

    print("\nFeature drift monitoring completed.")


if __name__ == "__main__":

    main()
