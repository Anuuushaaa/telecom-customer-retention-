import hashlib
import os
import re
import shutil
import sqlite3
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE = PROJECT_ROOT / "ci_artifacts" / "registry_minimal"
DESTINATION = PROJECT_ROOT / "ci_artifacts" / "registry_final"

LOCAL_USERNAME = os.environ.get("USERNAME", "").strip()
REPLACEMENT_USER = "ci-user"


def inventory(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def sanitize_database(database):

    if not LOCAL_USERNAME:
        raise RuntimeError("Windows username could not be identified.")

    with sqlite3.connect(database) as connection:

        connection.execute("PRAGMA secure_delete = ON")

        updates = [
            (
                "runs",
                "user_id",
                None,
            ),
            (
                "tags",
                "value",
                "key",
            ),
            (
                "logged_model_tags",
                "tag_value",
                "tag_key",
            ),
        ]

        expected_counts = {
            "runs": 6,
            "tags": 6,
            "logged_model_tags": 3,
        }

        for table, column, key_column in updates:

            condition = f"lower({column}) = lower(?)"
            parameters = [LOCAL_USERNAME]

            if key_column:
                condition += f" AND {key_column} = ?"
                parameters.append("mlflow.user")

            count = connection.execute(
                f"""
                UPDATE {table}
                SET {column} = ?
                WHERE {condition}
                """,
                [REPLACEMENT_USER, *parameters],
            ).rowcount

            if count != expected_counts[table]:
                raise RuntimeError(
                    f"Unexpected username metadata in {table}: {count}"
                )

            print(f"{table}: {count} fields sanitized")

        connection.commit()
        connection.execute("VACUUM")

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        if integrity != [("ok",)]:
            raise RuntimeError("Database integrity check failed.")

        if connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall():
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
                    f"Registry count changed: {table}"
                )

    print("Database integrity: PASSED")
    print("Registry counts: VERIFIED")


def remove_input_examples():

    modified = set()
    removed = set()

    model_files = sorted(
        (DESTINATION / "artifacts" / "models").rglob("MLmodel")
    )

    if len(model_files) != 3:
        raise RuntimeError("Expected three model packages.")

    for path in model_files:

        metadata = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )

        original_signature = metadata.get("signature")

        if not original_signature:
            raise RuntimeError("Model signature missing.")

        example_info = metadata.pop(
            "saved_input_example_info",
            None,
        )

        if not example_info:
            raise RuntimeError("Input example metadata missing.")

        for filename in (
            "input_example.json",
            "serving_input_example.json",
        ):

            example = path.parent / filename

            if not example.is_file():
                raise FileNotFoundError(example)

            removed.add(
                example.relative_to(DESTINATION).as_posix()
            )

            example.unlink()

        path.write_text(
            yaml.safe_dump(
                metadata,
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )

        verified = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )

        if verified.get("signature") != original_signature:
            raise RuntimeError("Model signature changed.")

        modified.add(
            path.relative_to(DESTINATION).as_posix()
        )

        print(
            "Input examples removed:",
            metadata["metadata"]["model_name"],
        )

    return modified, removed


def privacy_scan():

    patterns = {
        "Local username": re.escape(
            LOCAL_USERNAME.encode("utf-8")
        ),
        "Windows user path": rb"[A-Za-z]:[\\/]+Users[\\/]+",
        "Email address": (
            rb"[A-Za-z0-9._%+-]+@"
            rb"[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
        ),
        "GitHub token": (
            rb"ghp_[A-Za-z0-9]{20,}|"
            rb"github_pat_[A-Za-z0-9_]{20,}"
        ),
        "Private key": (
            rb"-----BEGIN (?:RSA |EC |OPENSSH )?"
            rb"PRIVATE KEY-----"
        ),
    }

    findings = []

    for path in DESTINATION.rglob("*"):

        if not path.is_file():
            continue

        content = path.read_bytes()

        for category, pattern in patterns.items():

            matches = re.findall(
                pattern,
                content,
                re.IGNORECASE,
            )

            if matches:
                findings.append(
                    (
                        path.relative_to(DESTINATION).as_posix(),
                        category,
                        len(matches),
                    )
                )

    if findings:

        for finding in findings:
            print(finding)

        raise RuntimeError(
            "Privacy pattern matches remain."
        )

    print("Privacy pattern scan: PASSED")


def main():

    print("=" * 60)
    print("FINAL CI REGISTRY SANITIZATION")
    print("=" * 60)

    if DESTINATION.exists():
        raise FileExistsError(
            "Final snapshot already exists."
        )

    original = inventory(SOURCE)

    if len(original) != 139:
        raise RuntimeError("Unexpected source inventory.")

    shutil.copytree(SOURCE, DESTINATION)

    try:

        sanitize_database(
            DESTINATION / "mlflow.db"
        )

        modified, removed = remove_input_examples()

        modified.add("mlflow.db")

        final = inventory(DESTINATION)

        if original.keys() - final.keys() != removed:
            raise RuntimeError("Unexpected removed files.")

        if final.keys() - original.keys():
            raise RuntimeError("Unexpected new files.")

        actual_changes = {
            key
            for key in original.keys() & final.keys()
            if original[key] != final[key]
        }

        if actual_changes != modified:
            raise RuntimeError("Unexpected file modifications.")

        if inventory(SOURCE) != original:
            raise RuntimeError("Source snapshot was modified.")

        privacy_scan()

        print("-" * 60)
        print("Original files:", len(original))
        print("Final files:", len(final))
        print("Removed examples:", len(removed))
        print("Modified metadata files:", len(modified))
        print("Model signatures: PRESERVED")
        print("Model binaries: UNCHANGED")
        print("Source snapshot: UNCHANGED")
        print("Final sanitization: SUCCESS")

    except BaseException:

        shutil.rmtree(DESTINATION)
        raise


if __name__ == "__main__":
    main()