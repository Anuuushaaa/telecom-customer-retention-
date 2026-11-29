
"""
Centralized configuration for Telecom Customer Retention monitoring.

Defines dataset provenance, feature types, monitoring paths,
drift thresholds and performance alert thresholds.

Monitoring thresholds are configurable project assumptions,
not universal industry standards.
"""

from dataclasses import dataclass
from pathlib import Path
import math

from src.validation import REQUIRED_FEATURES


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"
)

REPORTS_DIR = (
    PROJECT_ROOT / "reports" / "monitoring"
)

DATA_QUALITY_REPORTS_DIR = (
    REPORTS_DIR / "data_quality"
)

DRIFT_REPORTS_DIR = (
    REPORTS_DIR / "drift"
)

PERFORMANCE_REPORTS_DIR = (
    REPORTS_DIR / "performance"
)

SUMMARY_REPORTS_DIR = (
    REPORTS_DIR / "summary"
)


# ============================================================
# DATASET PROVENANCE
# ============================================================

EXPECTED_DATASET_SHA256 = (
    "88be4b93fbe0cc83421af1c503794c97c"
    "342eca914c1576db7c276e61d61358a"
)

EXPECTED_DATASET_ROWS = 7043

EXPECTED_TRAIN_ROWS = 4225

EXPECTED_VALIDATION_ROWS = 1409

EXPECTED_TEST_ROWS = 1409

RANDOM_STATE = 42

TEST_SIZE = 0.20

VALIDATION_SIZE = 0.20

REFERENCE_PARTITION = "train"

BASELINE_PARTITION = "validation"

MONITORING_MODE = "simulated_batch_monitoring"

EVIDENTLY_VERSION = "0.7.23"


# ============================================================
# MODEL CONFIGURATION
# ============================================================

REGISTERED_MODEL_NAME = "telecom-churn-classifier"

MODEL_ALIAS = "champion"

CUSTOMER_ID_COLUMN = "customerID"

TARGET_COLUMN = "Churn"

PROBABILITY_COLUMN = "churn_probability"

RAW_PROBABILITY_COLUMN = "raw_churn_probability"

PREDICTION_COLUMN = "prediction"


# ============================================================
# MONITORING FEATURES
# ============================================================

RAW_FEATURES = tuple(REQUIRED_FEATURES)

ENGINEERED_FEATURES = (
    "num_services_subscribed",
    "avg_monthly_spend",
    "tenure_bucket",
    "is_electronic_check",
)

NUMERICAL_FEATURES = (
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_services_subscribed",
    "avg_monthly_spend",
)

CATEGORICAL_FEATURES = tuple(
    column
    for column in RAW_FEATURES
    if column not in NUMERICAL_FEATURES
) + (
    "tenure_bucket",
    "is_electronic_check",
)

MONITORING_FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)

EXPECTED_FEATURE_COUNT = 23


# ============================================================
# MONITORING THRESHOLDS
# ============================================================

@dataclass(frozen=True)
class MonitoringConfig:
    """Configurable monitoring alert thresholds."""

    drift_warning: float = 0.30
    drift_critical: float = 0.50

    roc_auc_warning: float = 0.03
    roc_auc_critical: float = 0.05

    recall_warning: float = 0.05
    recall_critical: float = 0.10

    f1_warning: float = 0.05
    f1_critical: float = 0.10

    brier_warning: float = 0.02
    brier_critical: float = 0.05

    invalid_records_warning: float = 0.0
    invalid_records_critical: float = 0.05

    minimum_monitoring_rows: int = 100

    def __post_init__(self):

        threshold_pairs = (
            (
                "drift",
                self.drift_warning,
                self.drift_critical,
            ),
            (
                "roc_auc",
                self.roc_auc_warning,
                self.roc_auc_critical,
            ),
            (
                "recall",
                self.recall_warning,
                self.recall_critical,
            ),
            (
                "f1",
                self.f1_warning,
                self.f1_critical,
            ),
            (
                "brier",
                self.brier_warning,
                self.brier_critical,
            ),
            (
                "invalid_records",
                self.invalid_records_warning,
                self.invalid_records_critical,
            ),
        )

        for name, warning, critical in threshold_pairs:

            for value in (warning, critical):

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):

                    raise ValueError(
                        f"Invalid threshold for {name}."
                    )

            if warning >= critical:

                raise ValueError(
                    f"{name}: warning threshold must "
                    "be below critical threshold."
                )

        if (
            isinstance(self.minimum_monitoring_rows, bool)
            or not isinstance(
                self.minimum_monitoring_rows, int
            )
            or self.minimum_monitoring_rows < 2
        ):

            raise ValueError(
                "Minimum monitoring rows must be "
                "an integer of at least 2."
            )


DEFAULT_MONITORING_CONFIG = MonitoringConfig()


# ============================================================
# DIRECTORY INITIALIZATION
# ============================================================

def initialize_monitoring_directories():
    """Create directories for generated monitoring reports."""

    for directory in (
        DATA_QUALITY_REPORTS_DIR,
        DRIFT_REPORTS_DIR,
        PERFORMANCE_REPORTS_DIR,
        SUMMARY_REPORTS_DIR,
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_monitoring_features():
    """Verify feature definitions are complete and disjoint."""

    numerical = set(NUMERICAL_FEATURES)

    categorical = set(CATEGORICAL_FEATURES)

    expected = (
        set(RAW_FEATURES)
        | set(ENGINEERED_FEATURES)
    )

    if numerical & categorical:

        raise ValueError(
            "Numerical and categorical features overlap."
        )

    if numerical | categorical != expected:

        raise ValueError(
            "Monitoring feature definitions are incomplete."
        )

    if (
        len(MONITORING_FEATURES)
        != EXPECTED_FEATURE_COUNT
        or len(set(MONITORING_FEATURES))
        != EXPECTED_FEATURE_COUNT
    ):

        raise ValueError(
            "Unexpected monitoring feature count."
        )

    return True


# ============================================================
# CONFIGURATION SUMMARY
# ============================================================

def main():

    validate_monitoring_features()

    initialize_monitoring_directories()

    print("=" * 65)
    print("MONITORING CONFIGURATION")
    print("=" * 65)

    print("Monitoring mode:", MONITORING_MODE)

    print("Evidently version:", EVIDENTLY_VERSION)

    print("Dataset:", DATA_PATH)

    print("Reference partition:", REFERENCE_PARTITION)

    print("Baseline partition:", BASELINE_PARTITION)

    print("Expected dataset rows:", EXPECTED_DATASET_ROWS)

    print("Raw features:", len(RAW_FEATURES))

    print("Engineered features:", len(ENGINEERED_FEATURES))

    print("Numerical features:", len(NUMERICAL_FEATURES))

    print("Categorical features:", len(CATEGORICAL_FEATURES))

    print("Total monitoring features:", len(MONITORING_FEATURES))

    print("Registered model:", REGISTERED_MODEL_NAME)

    print("Model alias:", MODEL_ALIAS)

    print("Reports directory:", REPORTS_DIR)

    print("\nMonitoring thresholds:")

    for name, value in vars(
        DEFAULT_MONITORING_CONFIG
    ).items():

        print(f"  {name}: {value}")

    print("\nMonitoring configuration validated successfully.")


if __name__ == "__main__":

    main()
