
"""Prepare and verify the original Telco Churn dataset for CI."""

import csv
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import kagglehub


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_HANDLE = "blastchar/telco-customer-churn/versions/1"

SOURCE_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

DESTINATION = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"

EXPECTED_SHA256 = (
    "88be4b93fbe0cc83421af1c503794c97c"
    "342eca914c1576db7c276e61d61358a"
)

EXPECTED_SIZE = 977501
EXPECTED_ROWS = 7043

EXPECTED_COLUMNS = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def verify_dataset(path: Path) -> None:
    """Reject any dataset that differs from the original."""

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    actual_size = path.stat().st_size

    if actual_size != EXPECTED_SIZE:
        raise ValueError(
            f"Unexpected dataset size: {actual_size}"
        )

    actual_hash = calculate_sha256(path)

    if actual_hash != EXPECTED_SHA256:
        raise ValueError(
            f"Dataset SHA-256 mismatch: {actual_hash}"
        )

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.reader(file)
        columns = tuple(next(reader, []))

        if columns != EXPECTED_COLUMNS:
            raise ValueError("Unexpected dataset schema")

        row_count = sum(1 for _ in reader)

    if row_count != EXPECTED_ROWS:
        raise ValueError(
            f"Unexpected record count: {row_count}"
        )

    print(f"Dataset: {path.name}")
    print(f"Size: {actual_size} bytes")
    print(f"Records: {row_count}")
    print(f"Columns: {len(columns)}")
    print(f"SHA-256: {actual_hash}")
    print("Dataset integrity: PASSED")


def prepare_dataset() -> Path:
    """Download the dataset only when it is missing."""

    if DESTINATION.exists():
        print("Existing dataset found. Verifying integrity...")
        verify_dataset(DESTINATION)
        print("Existing dataset preserved.")
        return DESTINATION

    print(f"Downloading dataset: {DATASET_HANDLE}")

    download_directory = Path(
        kagglehub.dataset_download(DATASET_HANDLE)
    )

    source = download_directory / SOURCE_FILENAME

    verify_dataset(source)

    DESTINATION.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        dir=DESTINATION.parent
    ) as temporary_directory:

        temporary_path = (
            Path(temporary_directory) / SOURCE_FILENAME
        )

        shutil.copyfile(source, temporary_path)

        verify_dataset(temporary_path)

        if DESTINATION.exists():
            raise FileExistsError(
                "Destination appeared during preparation."
            )

        os.replace(temporary_path, DESTINATION)

    verify_dataset(DESTINATION)

    print("Original dataset prepared successfully.")

    return DESTINATION


def main() -> None:
    """Run dataset preparation."""

    print("=" * 60)
    print("TELECOM CUSTOMER RETENTION - CI DATA PREPARATION")
    print("=" * 60)

    prepare_dataset()

    print("=" * 60)
    print("CI DATA PREPARATION: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()
