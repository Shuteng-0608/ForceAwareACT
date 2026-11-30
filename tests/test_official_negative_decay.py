"""Signed official weights and presets, without device or SDK access."""
from copy import deepcopy
import json

import numpy as np
import pytest

from force_aware_act.control.contracts import ShadowConfig
from force_aware_act.control.deployment_config import ROOT, load_deployment_config
from force_aware_act.control.execution import ActionUnavailable, TemporalExecutor
from scripts.deployment import run_robot


PRESETS = [('km001', -.01), ('km01', -.1)]


def sample(k, *, count=19, mode='official', decay_ms=80):
    cfg = ShadowConfig(aggregation=mode, official_decay=k, decay_ms=decay_ms,
                       query_hz=100, action_chunk_len=20)
    ex = TemporalExecutor(0, 'test', cfg)
    for i in range(count):
        start = i * 10_000_000
        ex.submit(np.full((20, 7), i, dtype=float), query_id=i+1,
                  start_ns=start, observed_ns=start, available_ns=start+1,
                  now_ns=start+1, run_id='test')
    return ex.sample(count*10_000_000), ex


@pytest.mark.parametrize('k', [-.01, -.1, 0, .01, .1, 1.])
def test_signed_weights_match_direct_formula(k):
    proposal, _ = sample(k)
    expected = np.exp(-k*np.arange(19)); expected /= expected.sum()
    np.testing.assert_allclose(proposal['weights'], expected, rtol=1e-14)
    np.testing.assert_allclose(proposal['action_rad'], expected @ np.arange(19))
    weights = np.array(proposal['weights'])
    if k < 0:
        assert np.all(np.diff(weights) > 0)
    elif k > 0:
        assert np.all(np.diff(weights) < 0)


def test_negative_k01_matches_recency100_for_regular_candidates():
    official, _ = sample(-.1)
    recency, _ = sample(0, mode='recency', decay_ms=100)
    np.testing.assert_allclose(official['weights'], recency['weights'], rtol=1e-14)
    assert official['weighted_age_ms'] == pytest.approx(71.66729283508694)


@pytest.mark.parametrize('k', [-1e308, 1e308])
def test_finite_extreme_coefficient_does_not_overflow_normalization(k):
    p, _ = sample(k)
    assert np.isfinite(p['weights']).all()
    assert sum(p['weights']) == pytest.approx(1)
    assert np.argmax(p['weights']) == (18 if k < 0 else 0)


@pytest.mark.parametrize('k', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_coefficients_rejected(k):
    with pytest.raises(ValueError, match='finite'):
        ShadowConfig(official_decay=k)


def test_negative_weight_cannot_keep_expired_predictions_alive():
    _, ex = sample(-.1)
    with pytest.raises(ActionUnavailable):
        ex.sample(390_000_000)


def strip_comments(value):
    if isinstance(value, dict):
        return {k: strip_comments(v) for k,v in value.items() if k != '_comments'}
    if isinstance(value, list):
        return [strip_comments(v) for v in value]
    return value


@pytest.mark.parametrize('label,k', PRESETS)
def test_negative_preset_only_changes_coefficient_and_experiment_identity(label,k):
    directory = ROOT/'configs/deployment/sessions'
    path = directory/f'best_start_official_{label}_45s.json'
    base = strip_comments(json.loads((directory/'best_start_official_k001_45s.json').read_text()))
    trial = strip_comments(json.loads(path.read_text()))
    for d in (base,trial):
        d.pop('name'); d['run'].pop('reports_dir'); d['execution'].pop('official_decay')
    assert base == trial
    loaded = load_deployment_config(path,'act')
    assert loaded.selection.config.official_decay == k
    assert loaded.selection.config.action_chunk_len == 20
    assert loaded.seconds == loaded.max_seconds == 45
    assert loaded.selection.config.limits.max_command_step_rad == (0.03,)*7
    assert not json.loads(loaded.recording_json)['enabled']
    assert json.loads(loaded.recording_json)['hz'] == 5


@pytest.mark.parametrize('label,k', PRESETS)
def test_negative_preview_never_starts_hardware(label,k,monkeypatch,capsys):
    from scripts.deployment import run_contact_controller as shared
    monkeypatch.setattr(shared,'run_live',lambda *a,**kw:pytest.fail('hardware from preview'))
    path = ROOT/'configs/deployment/sessions'/f'best_start_official_{label}_45s.json'
    assert run_robot.main(['--config',str(path),'--model','act','--seconds','45']) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result['hardware_connected'] and not result['commands_sent']
    assert result['goal_selection']['config']['official_decay'] == k
    assert not result['input_recording']['enabled']
