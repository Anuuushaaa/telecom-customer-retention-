import hashlib
import re
import sqlite3
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE = PROJECT_ROOT / "docker_storage"
SNAPSHOT = PROJECT_ROOT / "ci_artifacts" / "registry_snapshot"

DATABASE = SNAPSHOT / "mlflow.db"

LOCAL_PATH_PATTERN = re.compile(
    r"[A-Za-z]:[\\/]+Users[\\/]+",
    re.IGNORECASE,
)


def calculate_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root):
    return {
        path.relative_to(root).as_posix(): calculate_hash(path)
        for path in root.rglob("*")
        if path.is_file()
    }


def sanitize_database():
    with sqlite3.connect(DATABASE) as connection:

        run_tags = connection.execute(
            """
            UPDATE tags
            SET value = ?
            WHERE key = ?
            """,
            ("telecom-customer-retention", "mlflow.source.name"),
        ).rowcount

        model_tags = connection.execute(
            """
            UPDATE logged_model_tags
            SET tag_value = ?
            WHERE tag_key = ?
            """,
            ("telecom-customer-retention", "mlflow.source.name"),
        ).rowcount

        if run_tags != 6 or model_tags != 3:
            raise RuntimeError("Unexpected source tag counts.")

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        if integrity != [("ok",)]:
            raise RuntimeError("Database integrity check failed.")

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        if violations:
            raise RuntimeError("Foreign key violations detected.")

        connection.commit()

        connection.execute("VACUUM")

    print("Run source tags sanitized:", run_tags)
    print("Model source tags sanitized:", model_tags)
    print("Database integrity: PASSED")


def sanitize_model_metadata():
    model_files = sorted(
        (SNAPSHOT / "artifacts" / "models").rglob("MLmodel")
    )

    if len(model_files) != 3:
        raise RuntimeError("Expected exactly three MLmodel files.")

    for path in model_files:
        metadata = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )

        model_id = metadata["model_id"]

        metadata["artifact_path"] = (
            f"mlflow-artifacts:/models/{model_id}/artifacts"
        )

        artifacts = metadata["flavors"]["python_function"]["artifacts"]

        for artifact in artifacts.values():
            relative_path = artifact["path"]

            artifact_path = (path.parent / relative_path).resolve()

            if not artifact_path.is_relative_to(path.parent.resolve()):
                raise RuntimeError("Unsafe artifact path.")

            if not artifact_path.is_file():
                raise RuntimeError(
                    f"Missing artifact: {relative_path}"
                )

            artifact["uri"] = relative_path

        sanitized = yaml.safe_dump(
            metadata,
            sort_keys=False,
            allow_unicode=True,
        )

        if LOCAL_PATH_PATTERN.search(sanitized):
            raise RuntimeError("Local path remains in MLmodel.")

        path.write_text(sanitized, encoding="utf-8")

        print("Sanitized:", metadata["metadata"]["model_name"])

    return {
        path.relative_to(SNAPSHOT).as_posix()
        for path in model_files
    }


def verify_changes(original, snapshot, allowed_changes):
    if original.keys() != snapshot.keys():
        raise RuntimeError("Snapshot file inventory changed.")

    changed = {
        key
        for key in original
        if original[key] != snapshot[key]
    }

    unexpected = changed - allowed_changes

    if unexpected:
        raise RuntimeError(
            f"Unexpected modified files: {unexpected}"
        )

    if changed != allowed_changes:
        raise RuntimeError("Expected metadata changes are missing.")

    print("Modified metadata files:", len(changed))
    print("Unchanged files:", len(original) - len(changed))
    print("Unexpected modifications: 0")


def main():
    print("=" * 60)
    print("CI REGISTRY METADATA SANITIZATION")
    print("=" * 60)

    if not DATABASE.is_file():
        raise FileNotFoundError(DATABASE)

    if SOURCE.resolve() == SNAPSHOT.resolve():
        raise RuntimeError("Source and snapshot must be separate.")

    original_before = inventory(SOURCE)
    snapshot_before = inventory(SNAPSHOT)

    if original_before != snapshot_before:
        raise RuntimeError(
            "Snapshot must be identical to the original before sanitization."
        )

    sanitize_database()

    allowed_changes = sanitize_model_metadata()
    allowed_changes.add("mlflow.db")

    snapshot_after = inventory(SNAPSHOT)

    verify_changes(
        original_before,
        snapshot_after,
        allowed_changes,
    )

    if inventory(SOURCE) != original_before:
        raise RuntimeError("Original registry was modified.")

    print("Original registry: UNCHANGED")
    print("Model binaries: UNCHANGED")
    print("Metadata sanitization: PASSED")


if __name__ == "__main__":
    main()