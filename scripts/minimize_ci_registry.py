import hashlib
import shutil
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    PROJECT_ROOT
    / "ci_artifacts"
    / "registry_snapshot"
)

DESTINATION = (
    PROJECT_ROOT
    / "ci_artifacts"
    / "registry_minimal"
)

EXPECTED_MODELS = {
    "m-06a6782b83a342959b05394ccbd5d1cf",
    "m-5efb21e7c0524338b17114bb681957a1",
    "m-983d15914fd04b949bfa716c7b917864",
}


def inventory(root):
    return {
        path.relative_to(root).as_posix(): {
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest(),
            "size": path.stat().st_size,
        }
        for path in root.rglob("*")
        if path.is_file()
    }


def verify_database(path):
    with sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro",
        uri=True,
    ) as connection:

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        if integrity != [("ok",)]:
            raise RuntimeError("Database integrity failed.")

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if violations:
            raise RuntimeError("Foreign key violations detected.")

        expected_counts = {
            "runs": 6,
            "registered_models": 1,
            "model_versions": 3,
            "logged_models": 3,
            "registered_model_aliases": 2,
        }

        for table, expected in expected_counts.items():
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            if count != expected:
                raise RuntimeError(
                    f"Unexpected count for {table}: {count}"
                )

            print(f"{table}: {count}")


def main():
    print("=" * 60)
    print("MINIMAL CI REGISTRY SNAPSHOT")
    print("=" * 60)

    if DESTINATION.exists():
        raise FileExistsError(
            "Minimal snapshot already exists."
        )

    database = SOURCE / "mlflow.db"
    models = SOURCE / "artifacts" / "models"

    if not database.is_file():
        raise FileNotFoundError(database)

    if not models.is_dir():
        raise FileNotFoundError(models)

    actual_models = {
        path.name
        for path in models.iterdir()
        if path.is_dir()
    }

    if actual_models != EXPECTED_MODELS:
        raise RuntimeError("Unexpected model package inventory.")

    original = inventory(SOURCE)

    expected = {
        name: metadata
        for name, metadata in original.items()
        if name == "mlflow.db"
        or name.startswith("artifacts/models/")
    }

    DESTINATION.mkdir(parents=True)

    try:
        shutil.copy2(
            database,
            DESTINATION / "mlflow.db",
        )

        shutil.copytree(
            models,
            DESTINATION / "artifacts" / "models",
        )

        minimal = inventory(DESTINATION)

        if minimal != expected:
            raise RuntimeError(
                "Minimal snapshot verification failed."
            )

        verify_database(DESTINATION / "mlflow.db")

        if inventory(SOURCE) != original:
            raise RuntimeError(
                "Source snapshot was modified."
            )

        original_size = sum(
            item["size"]
            for item in original.values()
        )

        minimal_size = sum(
            item["size"]
            for item in minimal.values()
        )

        reduction = (
            1 - minimal_size / original_size
        ) * 100

        print("-" * 60)
        print("Original files:", len(original))
        print("Minimal files:", len(minimal))
        print("Excluded files:", len(original) - len(minimal))
        print("Original bytes:", original_size)
        print("Minimal bytes:", minimal_size)
        print(f"Size reduction: {reduction:.2f}%")
        print("Model packages preserved: 3")
        print("SHA-256 verification: PASSED")
        print("Source snapshot: UNCHANGED")
        print("Minimal snapshot: SUCCESS")

    except BaseException:
        shutil.rmtree(DESTINATION)
        raise


if __name__ == "__main__":
    main()