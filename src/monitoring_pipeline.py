"""Run the complete simulated monitoring workflow and publish verified reports."""
import hashlib
import logging
import shutil
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from frontend.api_client import TelecomAPIClient
from src.monitoring_config import (DATA_PATH, REPORTS_DIR, DEFAULT_MONITORING_CONFIG,
    MONITORING_MODE, validate_monitoring_features)
from src.monitoring_data import (load_monitoring_partitions, get_active_model_info,
    collect_monitoring_predictions, select_monitoring_scenario, SUPPORTED_SCENARIOS,
    calculate_dataset_hash)
from src.data_quality_monitoring import run_data_quality_monitoring, assess_raw_data_quality, write_json_report
from src.drift_monitoring import run_all_drift_scenarios
from src.prediction_drift_monitoring import run_all_prediction_drift_scenarios
from src.model_performance_monitoring import run_all_performance_scenarios
from src.monitoring_alerts import run_unified_monitoring_alerts

LOGGER = logging.getLogger(__name__)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def inventory(root):
    root = Path(root)
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Unexpected symbolic link in reports.')
        if path.is_file() and path != root / 'execution_manifest.json':
            if not path.stat().st_size:
                raise ValueError(f'Empty report: {path.name}')
            result[path.relative_to(root).as_posix()] = {
                'sha256': calculate_dataset_hash(path), 'bytes': path.stat().st_size}
    return result


def verify_manifest(root, manifest):
    if inventory(root) != manifest['files']:
        raise ValueError('Report inventory or SHA-256 mismatch.')
    return True


def publish_reports(stage, destination):
    """Same-filesystem rename with rollback on ordinary publication errors."""
    stage, destination = Path(stage), Path(destination)
    backup = destination.parent / f'.{destination.name}.backup-{uuid4().hex}'
    if destination.exists():
        destination.rename(backup)
    try:
        stage.rename(destination)
    except BaseException:
        if backup.exists():
            backup.rename(destination)
        raise
    if backup.exists():
        try:
            shutil.rmtree(backup)
        except OSError:
            LOGGER.warning('Previous reports retained at %s', backup)


def run_monitoring_pipeline(data_path=DATA_PATH, reports_root=REPORTS_DIR,
                            client=None, config=DEFAULT_MONITORING_CONFIG):
    destination = Path(reports_root).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / f'.{destination.name}.lock'
    # Exclusive directory creation prevents simultaneous orchestrator writers.
    lock.mkdir()
    stage = None
    execution_id = uuid4().hex
    started = utc_now()
    clock = time.perf_counter()
    timings = {}

    def execute(name, function, *args, **kwargs):
        LOGGER.info('execution=%s stage=%s started', execution_id, name)
        begin = time.perf_counter()
        result = function(*args, **kwargs)
        timings[name] = round(time.perf_counter() - begin, 6)
        LOGGER.info('execution=%s stage=%s completed', execution_id, name)
        return result

    try:
        stage = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.stage-', dir=destination.parent))
        validate_monitoring_features()
        partitions = execute('dataset', load_monitoring_partitions, data_path)
        client = client if client is not None else TelecomAPIClient()
        model_info = execute('model', get_active_model_info, client)
        quality = execute('quality', run_data_quality_monitoring,
            partitions.reference, partitions.validation,
            reports_dir=stage / 'data_quality', config=config)
        if not quality['evidently_report_generated']:
            raise ValueError('Data quality gate blocked monitoring.')
        for scenario in SUPPORTED_SCENARIOS:
            raw = select_monitoring_scenario(partitions.validation, scenario, config=config)
            check = assess_raw_data_quality(raw, config=config)
            if check['invalid_rows'] or check['structural_errors']:
                raise ValueError(f'Data quality gate blocked {scenario}.')
        reference = execute('reference_predictions', collect_monitoring_predictions,
            partitions.reference, client, model_info, 'training_reference', config=config)
        baseline = execute('validation_predictions', collect_monitoring_predictions,
            partitions.validation, client, model_info, 'baseline', config=config)
        execute('feature_drift', run_all_drift_scenarios,
            reports_dir=stage / 'drift', config=config, partitions=partitions)
        execute('prediction_drift', run_all_prediction_drift_scenarios,
            reports_dir=stage / 'drift' / 'prediction_target', client=client,
            config=config, partitions=partitions, reference_batch=reference, baseline_batch=baseline)
        execute('performance', run_all_performance_scenarios,
            reports_dir=stage / 'performance', client=client, config=config,
            partitions=partitions, baseline_batch=baseline)
        health, alerts, summary = execute('alerts', run_unified_monitoring_alerts,
            reports_root=stage, config=config, partitions=partitions)
        if (summary['model_info'] != model_info or get_active_model_info(client) != model_info
                or calculate_dataset_hash(data_path) != partitions.dataset_sha256):
            raise ValueError('Dataset or model provenance changed during execution.')
        if len(health) != len(SUPPORTED_SCENARIOS) or len(alerts) != 55 or not summary['assessment_complete']:
            raise ValueError('Incomplete monitoring assessments.')
        files = inventory(stage)
        if len(files) != 87:
            raise ValueError(f'Expected 87 report files, found {len(files)}.')
        manifest = {'execution_id': execution_id, 'execution_status': 'SUCCESS',
            'monitoring_status': summary['overall_status'], 'monitoring_mode': MONITORING_MODE,
            'started_at': started, 'completed_at': utc_now(),
            'duration_seconds': round(time.perf_counter()-clock, 6), 'stage_seconds': timings,
            'dataset_sha256': partitions.dataset_sha256, 'model_info': model_info,
            'threshold_configuration': asdict(config), 'reference_rows': len(reference.data),
            'validation_rows': len(baseline.data), 'prediction_rows': len(reference.data)+len(baseline.data),
            'reserved_test_rows': partitions.test_row_count, 'total_assessments': len(alerts),
            'automatic_retraining': False, 'automatic_model_promotion': False,
            'file_count': len(files), 'files': files}
        write_json_report(manifest, stage / 'execution_manifest.json')
        verify_manifest(stage, manifest)
        publish_reports(stage, destination)
        return manifest
    except Exception:
        LOGGER.exception('execution=%s failed; reports not published', execution_id)
        raise
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)
        lock.rmdir()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    manifest = run_monitoring_pipeline()
    for key in ('execution_id', 'execution_status', 'monitoring_status', 'prediction_rows',
                'total_assessments', 'file_count', 'duration_seconds'):
        print(f'{key}: {manifest[key]}')
    print('Reports:', REPORTS_DIR)


if __name__ == '__main__':
    main()
