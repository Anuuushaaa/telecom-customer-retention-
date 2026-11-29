"""Read-only, integrity-checked monitoring report access."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from dataclasses import dataclass
from io import BytesIO

import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "reports" / "monitoring"
SCENARIOS = ("baseline", "short_tenure", "month_to_month", "fiber_optic", "high_monthly_charges")
MODEL_FIELDS = ("registered_model_name", "model_alias", "model_version", "model_name",
                "calibration_method", "classification_threshold", "run_id")


def parse_json(data):
    def reject(value):
        raise ValueError(f"Invalid JSON constant: {value}")
    result = json.loads(data, parse_constant=reject)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")
    return result


def safe_path(root, name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or
            "\\" in name or ":" in name or path.as_posix() != name):
        raise ValueError("Invalid report path.")
    candidate = root
    for part in path.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError("Symbolic links are not allowed.")
    return candidate


@dataclass
class MonitoringReports:
    root: Path
    manifest: dict
    manifest_bytes: bytes

    def read_bytes(self, name):
        entry = self.manifest["files"].get(name)
        if entry is None:
            raise ValueError("Report is not listed in the manifest.")
        data = safe_path(self.root, name).read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Report integrity mismatch: {name}")
        self.check_generation()
        return data

    def check_generation(self):
        if safe_path(self.root, "execution_manifest.json").read_bytes() != self.manifest_bytes:
            raise ValueError("Monitoring reports changed; refresh the dashboard.")

    def read_json(self, name):
        return parse_json(self.read_bytes(name))

    def read_csv(self, name):
        return pd.read_csv(BytesIO(self.read_bytes(name)))

    def matches_model(self, model_info):
        saved = self.manifest["model_info"]
        return bool(model_info) and all(
            field in model_info and field in saved and
            str(model_info[field]) == str(saved[field]) for field in MODEL_FIELDS
        )

    def scenario(self, scenario):
        if scenario not in SCENARIOS:
            raise ValueError("Unknown monitoring scenario.")
        paths = {
            "feature": f"drift/{scenario}/feature_drift_summary.json",
            "prediction": f"drift/prediction_target/{scenario}/prediction_drift_summary.json",
            "performance": f"performance/{scenario}/performance_summary.json",
        }
        result = {key: self.read_json(name) for key, name in paths.items()}
        for key, report in result.items():
            if (report["scenario"] != scenario or
                report["dataset_sha256"] != self.manifest["dataset_sha256"] or
                report["monitoring_mode"] != self.manifest["monitoring_mode"]):
                raise ValueError("Scenario report provenance mismatch.")
            if key != "feature" and report["model_info"] != self.manifest["model_info"]:
                raise ValueError("Scenario model mismatch.")
        return result


def load_monitoring_reports(root=DEFAULT_ROOT):
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Symbolic report root is not allowed.")
    raw = safe_path(root, "execution_manifest.json").read_bytes()
    manifest = parse_json(raw)
    files = manifest["files"]
    if (manifest["execution_status"] != "SUCCESS" or
        manifest["monitoring_mode"] != "simulated_batch_monitoring" or
        not isinstance(files, dict) or not files or
        manifest["file_count"] != len(files)):
        raise ValueError("Invalid monitoring execution manifest.")
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected symbolic link.")
        if path.is_file() and path != root / "execution_manifest.json":
            actual.add(path.relative_to(root).as_posix())
    if actual != set(files):
        raise ValueError("Report inventory mismatch.")
    reports = MonitoringReports(root, manifest, raw)
    for name in files:
        reports.read_bytes(name)
    health = reports.read_json("summary/monitoring_health_summary.json")
    alerts = reports.read_json("summary/monitoring_alerts.json")
    for report in (health, alerts):
        for field in ("dataset_sha256", "model_info", "monitoring_mode", "total_assessments"):
            if report[field] != manifest[field]:
                raise ValueError(f"Summary provenance mismatch: {field}")
    if health["overall_status"] != manifest["monitoring_status"]:
        raise ValueError("Monitoring status mismatch.")
    if len(alerts["alerts"]) != manifest["total_assessments"]:
        raise ValueError("Alert count mismatch.")
    if set(item["scenario"] for item in health["scenarios"]) != set(SCENARIOS):
        raise ValueError("Scenario inventory mismatch.")
    reports.check_generation()
    return reports
