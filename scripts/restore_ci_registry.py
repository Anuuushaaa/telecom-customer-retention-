import argparse
import hashlib
import shutil
import sqlite3
import stat
import tempfile
import zipfile

from contextlib import closing
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ARCHIVE = (
    PROJECT_ROOT
    / "ci_artifacts"
    / "telecom-registry-v1.zip"
)

DEFAULT_DESTINATION = (
    PROJECT_ROOT
    / "ci_artifacts"
    / "registry_restored"
)

EXPECTED_SHA256 = (
    "94187160eca3b89e0ab4cbbd45bb9260"
    "f03f9c814359235b59f0ea277c7fea9b"
)

EXPECTED_ARCHIVE_SIZE = 572038
EXPECTED_FILE_COUNT = 133

MAX_EXTRACTED_BYTES = 20 * 1024 * 1024

EXPECTED_MODEL_IDS = {
    "m-06a6782b83a342959b05394ccbd5d1cf",
    "m-5efb21e7c0524338b17114bb681957a1",
    "m-983d15914fd04b949bfa716c7b917864",
}


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def inventory(root):

    return {
        path.relative_to(root).as_posix():
        calculate_sha256(path)
        for path in root.rglob("*")
        if path.is_file()
    }


def verify_archive(archive):

    if not archive.is_file():
        raise FileNotFoundError(archive)

    if archive.stat().st_size != EXPECTED_ARCHIVE_SIZE:
        raise RuntimeError("Unexpected archive size.")

    actual_hash = calculate_sha256(archive)

    if actual_hash != EXPECTED_SHA256:
        raise RuntimeError("Archive checksum mismatch.")

    print("Archive SHA256: VERIFIED")


def validate_members(archive):

    members = archive.infolist()

    seen = set()
    file_count = 0
    total_bytes = 0

    for member in members:

        name = member.filename
        path = PurePosixPath(name)

        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or not path.parts
            or name.rstrip("/") != path.as_posix()
        ):
            raise RuntimeError(
                f"Unsafe archive path: {name}"
            )

        normalized = path.as_posix().casefold()

        if normalized in seen:
            raise RuntimeError(
                f"Duplicate archive entry: {name}"
            )

        seen.add(normalized)

        mode = member.external_attr >> 16
        file_type = stat.S_IFMT(mode)

        if file_type not in (
            0,
            stat.S_IFREG,
            stat.S_IFDIR,
        ):
            raise RuntimeError(
                f"Unsupported archive entry: {name}"
            )

        if member.flag_bits & 1:
            raise RuntimeError(
                "Encrypted archive entries are unsupported."
            )

        if not member.is_dir():

            file_count += 1
            total_bytes += member.file_size

    if file_count != EXPECTED_FILE_COUNT:
        raise RuntimeError(
            f"Unexpected file count: {file_count}"
        )

    if total_bytes > MAX_EXTRACTED_BYTES:
        raise RuntimeError(
            "Archive exceeds extraction size limit."
        )

    print("Archive paths: VERIFIED")
    print("Archive file count:", file_count)

    return members


def verify_database(database):

    if not database.is_file():
        raise FileNotFoundError(database)

    with closing(
        sqlite3.connect(
            database.resolve().as_uri() + "?mode=ro",
            uri=True,
        )
    ) as connection:

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        if integrity != [("ok",)]:
            raise RuntimeError(
                "Registry database integrity check failed."
            )

        if connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall():
            raise RuntimeError(
                "Registry foreign key violations detected."
            )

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
                    f"Unexpected registry count: {table}"
                )

        aliases = dict(
            connection.execute(
                """
                SELECT alias, version
                FROM registered_model_aliases
                WHERE name = ?
                """,
                ("telecom-churn-classifier",),
            ).fetchall()
        )

        aliases = {
            key: str(value)
            for key, value in aliases.items()
        }

        if aliases != {
            "champion": "2",
            "challenger": "1",
        }:
            raise RuntimeError(
                "Unexpected registry aliases."
            )

        versions = connection.execute(
            """
            SELECT version, status
            FROM model_versions
            WHERE name = ?
            """,
            ("telecom-churn-classifier",),
        ).fetchall()

        actual_versions = {
            str(version): status
            for version, status in versions
        }

        if actual_versions != {
            "1": "READY",
            "2": "READY",
            "3": "READY",
        }:
            raise RuntimeError(
                "Unexpected registered model status."
            )

    print("Database integrity: PASSED")
    print("Registry counts: VERIFIED")
    print("Database connection: CLOSED")
    print("Champion: 2")
    print("Challenger: 1")


def verify_model_packages(root):

    models = root / "artifacts" / "models"

    if not models.is_dir():
        raise FileNotFoundError(models)

    actual_ids = {
        path.name
        for path in models.iterdir()
        if path.is_dir()
    }

    if actual_ids != EXPECTED_MODEL_IDS:
        raise RuntimeError(
            "Unexpected model package inventory."
        )

    for model_id in sorted(EXPECTED_MODEL_IDS):

        package = models / model_id / "artifacts"

        required_files = [
            "MLmodel",
            "python_model.pkl",
            "requirements.txt",
            "conda.yaml",
            "python_env.yaml",
        ]

        for filename in required_files:

            if not (package / filename).is_file():
                raise RuntimeError(
                    f"Missing package file: {filename}"
                )

        for filename in (
            "input_example.json",
            "serving_input_example.json",
        ):

            if (package / filename).exists():
                raise RuntimeError(
                    "Unexpected customer input example."
                )

        print("Model package verified:", model_id)

    print("All three model packages: VERIFIED")


def extract_archive(archive, staging):

    with zipfile.ZipFile(archive) as zipped:

        members = validate_members(zipped)

        for member in members:

            target = staging.joinpath(
                *PurePosixPath(member.filename).parts
            )

            if member.is_dir():

                target.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                continue

            target.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with zipped.open(member) as source:
                with target.open("xb") as output:

                    shutil.copyfileobj(
                        source,
                        output,
                    )

    print("Archive extraction: PASSED")


def publish_registry(staging, destination):

    expected = inventory(staging)

    if len(expected) != EXPECTED_FILE_COUNT:
        raise RuntimeError(
            "Staging file count mismatch."
        )

    # Reserve the destination without overwriting
    # an existing registry.

    destination.mkdir(
        parents=False,
        exist_ok=False,
    )

    try:

        # Copy instead of renaming to avoid Windows
        # directory locking and OneDrive rename issues.

        shutil.copytree(
            staging,
            destination,
            dirs_exist_ok=True,
            copy_function=shutil.copyfile,
        )

        restored = inventory(destination)

        if restored != expected:
            raise RuntimeError(
                "Restored registry checksum mismatch."
            )

        verify_database(
            destination / "mlflow.db"
        )

        if inventory(destination) != expected:
            raise RuntimeError(
                "Registry changed during verification."
            )

        print("Registry copy: PASSED")
        print("Byte-for-byte verification: PASSED")

    except BaseException:

        try:
            shutil.rmtree(destination)

        except OSError as cleanup_error:

            raise RuntimeError(
                "Restoration failed and the incomplete "
                f"destination could not be removed: "
                f"{destination}"
            ) from cleanup_error

        raise


def restore_registry(archive, destination):

    archive = archive.resolve()
    destination = destination.resolve()

    if destination.exists():
        raise FileExistsError(
            f"Destination already exists: {destination}"
        )

    verify_archive(archive)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Use the operating system's temporary directory
    # rather than a temporary folder inside OneDrive.

    with tempfile.TemporaryDirectory(
        prefix="telecom_registry_restore_",
    ) as temporary:

        staging = Path(temporary) / "registry"
        staging.mkdir()

        extract_archive(
            archive,
            staging,
        )

        extracted = inventory(staging)

        if len(extracted) != EXPECTED_FILE_COUNT:
            raise RuntimeError(
                "Extracted file count mismatch."
            )

        verify_database(
            staging / "mlflow.db"
        )

        verify_model_packages(staging)

        if inventory(staging) != extracted:
            raise RuntimeError(
                "Staging files changed during verification."
            )

        publish_registry(
            staging,
            destination,
        )

    print("-" * 60)
    print("Restored files:", EXPECTED_FILE_COUNT)
    print("Destination:", destination)
    print("Registry restoration: SUCCESS")


def main():

    parser = argparse.ArgumentParser(
        description="Restore the verified CI MLflow registry."
    )

    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
    )

    parser.add_argument(
        "--destination",
        type=Path,
        default=DEFAULT_DESTINATION,
    )

    args = parser.parse_args()

    print("=" * 60)
    print("CI REGISTRY RESTORATION")
    print("=" * 60)

    restore_registry(
        args.archive,
        args.destination,
    )


if __name__ == "__main__":
    main()