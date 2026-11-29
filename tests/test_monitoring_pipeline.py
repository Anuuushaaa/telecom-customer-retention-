"""Orchestration and publication tests; no live API or Docker required."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import monitoring_pipeline as pipeline
from src.monitoring_data import load_monitoring_partitions


@pytest.fixture(scope='module')
def partitions():
    return load_monitoring_partitions()


@pytest.fixture
def workflow(monkeypatch, tmp_path, partitions):
    destination = tmp_path / 'monitoring'
    model = {'model_name': 'xgboost', 'model_version': '2'}
    client = object()
    data_path = pipeline.DATA_PATH
    monkeypatch.setattr(pipeline, 'load_monitoring_partitions', Mock(return_value=partitions))
    monkeypatch.setattr(pipeline, 'get_active_model_info', Mock(return_value=model))
    monkeypatch.setattr(pipeline, 'run_data_quality_monitoring', Mock(return_value={'evidently_report_generated': True}))
    monkeypatch.setattr(pipeline, 'collect_monitoring_predictions', Mock(side_effect=lambda raw, *a, **kw: SimpleNamespace(data=raw)))
    for name in ('run_all_drift_scenarios', 'run_all_prediction_drift_scenarios', 'run_all_performance_scenarios'):
        monkeypatch.setattr(pipeline, name, Mock())

    def alerts(**kwargs):
        root = kwargs['reports_root']
        for i in range(87):
            (root / f'report-{i}.json').write_text('{}', encoding='utf-8')
        return [None]*5, [None]*55, {'model_info': model, 'assessment_complete': True, 'overall_status': 'CRITICAL'}

    monkeypatch.setattr(pipeline, 'run_unified_monitoring_alerts', Mock(side_effect=alerts))
    return SimpleNamespace(destination=destination, client=client, data_path=data_path, model=model, partitions=partitions)


def run(workflow):
    return pipeline.run_monitoring_pipeline(data_path=workflow.data_path, reports_root=workflow.destination, client=workflow.client)


def assert_clean(destination):
    assert not (destination.parent / f'.{destination.name}.lock').exists()
    assert not list(destination.parent.glob(f'.{destination.name}.stage-*'))


def test_success(workflow):
    manifest = run(workflow)
    assert manifest['execution_status'] == 'SUCCESS'
    assert manifest['monitoring_status'] == 'CRITICAL'
    assert manifest['prediction_rows'] == 5634
    assert manifest['reference_rows'] == 4225
    assert manifest['validation_rows'] == 1409
    assert manifest['reserved_test_rows'] == 1409
    assert manifest['total_assessments'] == 55
    assert manifest['file_count'] == 87
    assert manifest['automatic_retraining'] is False
    assert manifest['automatic_model_promotion'] is False
    assert manifest['dataset_sha256'] == workflow.partitions.dataset_sha256
    assert manifest['duration_seconds'] >= 0
    assert len(manifest['stage_seconds']) == 9
    assert all(v >= 0 for v in manifest['stage_seconds'].values())
    assert len(list(workflow.destination.rglob('*'))) == 88
    assert json.loads((workflow.destination / 'execution_manifest.json').read_text()) == manifest
    assert pipeline.verify_manifest(workflow.destination, manifest)
    assert_clean(workflow.destination)


def test_prediction_reuse(workflow):
    run(workflow)
    calls = pipeline.collect_monitoring_predictions.call_args_list
    assert len(calls) == 2
    assert calls[0].args[0] is workflow.partitions.reference
    assert calls[1].args[0] is workflow.partitions.validation
    drift = pipeline.run_all_prediction_drift_scenarios.call_args.kwargs
    performance = pipeline.run_all_performance_scenarios.call_args.kwargs
    assert drift['baseline_batch'] is performance['baseline_batch']
    assert drift['reference_batch'].data is workflow.partitions.reference
    assert drift['baseline_batch'].data is workflow.partitions.validation
    assert pipeline.load_monitoring_partitions.call_count == 1


@pytest.mark.parametrize('stage', ['load_monitoring_partitions', 'get_active_model_info', 'run_data_quality_monitoring', 'collect_monitoring_predictions', 'run_all_drift_scenarios', 'run_all_prediction_drift_scenarios', 'run_all_performance_scenarios', 'run_unified_monitoring_alerts'])
def test_failure_preserves_previous_reports(workflow, stage):
    workflow.destination.mkdir()
    old = workflow.destination / 'previous.json'
    old.write_text('previous')
    getattr(pipeline, stage).side_effect = RuntimeError('injected failure')
    with pytest.raises(RuntimeError, match='injected failure'):
        run(workflow)
    assert old.read_text() == 'previous'
    assert list(workflow.destination.iterdir()) == [old]
    assert_clean(workflow.destination)


def test_quality_gate(workflow):
    pipeline.run_data_quality_monitoring.return_value = {'evidently_report_generated': False}
    with pytest.raises(ValueError, match='Data quality gate'):
        run(workflow)
    pipeline.collect_monitoring_predictions.assert_not_called()
    assert not workflow.destination.exists()
    assert_clean(workflow.destination)


def test_model_change(workflow):
    pipeline.get_active_model_info.side_effect = [workflow.model, {'model_version': '3'}]
    with pytest.raises(ValueError, match='provenance changed'):
        run(workflow)
    assert_clean(workflow.destination)


def test_concurrent_lock(workflow):
    lock = workflow.destination.parent / '.monitoring.lock'
    lock.mkdir()
    with pytest.raises(FileExistsError):
        run(workflow)
    assert lock.is_dir()
    pipeline.load_monitoring_partitions.assert_not_called()


def test_repeat_publication(workflow):
    first = run(workflow)
    (workflow.destination / 'obsolete.txt').write_text('old')
    second = run(workflow)
    assert first['execution_id'] != second['execution_id']
    assert not (workflow.destination / 'obsolete.txt').exists()
    assert not list(workflow.destination.parent.glob('.monitoring.backup-*'))
    assert_clean(workflow.destination)


@pytest.mark.parametrize('change', ['modify', 'delete', 'add'])
def test_manifest_detects_tampering(tmp_path, change):
    report = tmp_path / 'report.json'
    report.write_text('{}')
    manifest = {'files': pipeline.inventory(tmp_path)}
    if change == 'modify':
        report.write_text('[]')
    elif change == 'delete':
        report.unlink()
    else:
        (tmp_path / 'extra.json').write_text('{}')
    with pytest.raises(ValueError, match='mismatch'):
        pipeline.verify_manifest(tmp_path, manifest)


def test_inventory_empty_file(tmp_path):
    (tmp_path / 'empty.json').touch()
    with pytest.raises(ValueError, match='Empty report'):
        pipeline.inventory(tmp_path)


def test_inventory_excludes_manifest(tmp_path):
    (tmp_path / 'execution_manifest.json').write_text('{}')
    assert pipeline.inventory(tmp_path) == {}


def test_publish_rollback(tmp_path, monkeypatch):
    destination = tmp_path / 'monitoring'
    destination.mkdir()
    (destination / 'old.txt').write_text('old')
    stage = tmp_path / 'stage'
    stage.mkdir()
    (stage / 'new.txt').write_text('new')
    original = Path.rename

    def fail_stage(self, target):
        if self == stage:
            raise OSError('rename failure')
        return original(self, target)

    monkeypatch.setattr(Path, 'rename', fail_stage)
    with pytest.raises(OSError, match='rename failure'):
        pipeline.publish_reports(stage, destination)
    assert (destination / 'old.txt').read_text() == 'old'
    assert (stage / 'new.txt').read_text() == 'new'
    assert not list(tmp_path.glob('.monitoring.backup-*'))
