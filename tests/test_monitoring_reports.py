"""Integration checks against the published monitoring reports."""
import hashlib
import json
import shutil

import pytest
from frontend.monitoring_reports import (
    DEFAULT_ROOT, SCENARIOS, MODEL_FIELDS, load_monitoring_reports,
    safe_path, parse_json,
)

EXPECTED = {
    'baseline': (0, 0, 'STABLE', 'PASS'),
    'short_tenure': (16, 3, 'DRIFTED', 'CRITICAL'),
    'month_to_month': (10, 3, 'DRIFTED', 'CRITICAL'),
    'fiber_optic': (13, 3, 'DRIFTED', 'WARNING'),
    'high_monthly_charges': (15, 2, 'STABLE', 'WARNING'),
}

@pytest.fixture(scope='module')
def reports():
    return load_monitoring_reports()


def test_manifest(reports):
    m = reports.manifest
    assert m['execution_status'] == 'SUCCESS'
    assert m['monitoring_status'] == 'CRITICAL'
    assert m['file_count'] == len(m['files']) == 87
    assert m['prediction_rows'] == 5634
    assert m['total_assessments'] == 55
    assert m['automatic_retraining'] is False
    assert m['automatic_model_promotion'] is False

@pytest.mark.parametrize('scenario', SCENARIOS)
def test_scenario(reports, scenario):
    f, p, t = (reports.scenario(scenario)[k] for k in ('feature','prediction','performance'))
    count, prediction, target, status = EXPECTED[scenario]
    assert f['total_features'] == 23
    assert f['drifted_feature_count'] == count
    assert p['prediction_drift_count'] == prediction
    assert p['target_status'] == target
    assert t['overall_status'] == status
    assert t['evidently_verified_metric_count'] == 10


def test_quality(reports):
    q = reports.read_json('data_quality/data_quality_summary.json')
    assert q['overall_status'] == 'PASS'
    for key, n in [('reference',4225),('current',1409)]:
        assert q[key]['total_rows'] == n
        assert q[key]['invalid_rows'] == 0


def test_baseline_metrics(reports):
    m = reports.scenario('baseline')['performance']['current_metrics']
    assert m['roc_auc'] == pytest.approx(.8397065282)
    assert m['recall'] == pytest.approx(.5267379679)
    assert m['f1'] == pytest.approx(.5845697329)
    assert m['brier_score'] == pytest.approx(.1371562127)
    assert [m[k] for k in ('true_negatives','false_positives','false_negatives','true_positives')] == [932,103,177,197]


def test_alert_counts(reports):
    h = reports.read_json('summary/monitoring_health_summary.json')
    assert h['status_counts'] == {'PASS':37,'WARNING':7,'CRITICAL':11,'NOT_AVAILABLE':0}

@pytest.mark.parametrize('field', MODEL_FIELDS)
def test_model_mismatch(reports, field):
    model = dict(reports.manifest['model_info'])
    assert reports.matches_model(model)
    model[field] = 'different'
    assert not reports.matches_model(model)


def test_offline_model(reports):
    assert not reports.matches_model(None)

@pytest.mark.parametrize('name', ['../secret','/absolute','a/../b','a\\b','C:/file','a//b',''])
def test_unsafe_paths(tmp_path, name):
    with pytest.raises(ValueError):
        safe_path(tmp_path,name)

@pytest.mark.parametrize('raw', [b'[]',b'{"x":NaN}',b'{"x":Infinity}',b'broken'])
def test_invalid_json(raw):
    with pytest.raises(ValueError):
        parse_json(raw)

@pytest.mark.parametrize('change', ['modify','delete','add','manifest'])
def test_corruption(tmp_path, change):
    root = tmp_path/'monitoring'
    shutil.copytree(DEFAULT_ROOT,root)
    r = load_monitoring_reports(root)
    name = 'data_quality/data_quality_summary.json'
    path = root/name
    if change == 'modify':
        path.write_bytes(path.read_bytes()+b' ')
    elif change == 'delete':
        path.unlink()
    elif change == 'add':
        (root/'unexpected.txt').write_text('unexpected')
    else:
        manifest = root/'execution_manifest.json'
        manifest.write_bytes(manifest.read_bytes()+b' ')
        with pytest.raises(ValueError):
            r.check_generation()
        return
    with pytest.raises((ValueError,OSError)):
        load_monitoring_reports(root)


def test_download_formats(reports):
    for suffix in ('html','json','csv'):
        name = next(n for n in reports.manifest['files'] if n.endswith('.'+suffix))
        data = reports.read_bytes(name)
        assert hashlib.sha256(data).hexdigest() == reports.manifest['files'][name]['sha256']
        if suffix == 'html':
            assert b'<html' in data.lower() or b'<!doctype html' in data.lower()
        elif suffix == 'json':
            json.loads(data)
        else:
            assert not reports.read_csv(name).empty
