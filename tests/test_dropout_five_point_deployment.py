"""Dropout ablations keep checkpoint selection separate from robot configuration."""
import json

import pytest

from force_aware_act.control.deployment_config import DEFAULT_REGISTRY, ROOT, load_deployment_config
from force_aware_act.real_robot.config import RealRobotDataConfig
from scripts.deployment import run_contact_controller, run_robot


CONFIG = ROOT / 'configs/deployment/sessions/collection_stiffness.json'
ARCHIVE = '/home/shutiao/ForceAwareACT_workspace/model_library/5points_x12_59_v3_20261105_dropout'
VARIANTS = [('act', 'dual', None, None), ('act', 'd455', None, None)] + [
    (kind, camera, count, ms)
    for kind in ('contact', 'motion')
    for camera in ('dual', 'd455')
    for count, ms in ((20, 10), (4, 50))
]
CASES = [(number + (10 if dropout else 0), kind, camera, count, ms, dropout)
         for dropout in (0., .01)
         for number, (kind, camera, count, ms) in enumerate(VARIANTS, 1)]


def model_name(kind, camera, count, ms, dropout):
    force = '' if kind == 'act' else f'_h{count}x{ms}_f{count}x{ms}'
    return f'{kind}_5points_{camera}{force}_chunk100_dropout' + ('0p01' if dropout else '0p00')


@pytest.mark.parametrize('number,kind,camera,count,ms,dropout', CASES)
@pytest.mark.parametrize('hz', [50, 100])
def test_model_mapping_shared_settings_and_no_device_preview(number, kind, camera, count, ms, dropout,
                                                           hz, monkeypatch, capsys):
    name = model_name(kind, camera, count, ms, dropout)
    before = CONFIG.read_bytes()
    selected = load_deployment_config(CONFIG, name, goal_id='x14y08', query_hz=hz)
    reference = load_deployment_config(CONFIG, 'act_5points_d455_chunk100', goal_id='x14y08', query_hz=hz)
    manifest = json.loads(selected.model_manifest_json)
    cfg = RealRobotDataConfig.from_dict(manifest['data_contract']['config'])
    assert selected.policy_kind == manifest['model_kind'] == kind
    assert manifest['model_library_id'] == number
    assert manifest['model_config']['dropout'] == manifest['training_dropout'] == dropout
    source_kind = 'contact_zero' if kind == 'contact' else kind
    force = '' if kind == 'act' else f'_h{count}x{ms}_f{count}x{ms}'
    suffix = '0p01' if dropout else '0p00'
    directory = f'{number:02d}_{source_kind}_{camera}{force}_dropout{suffix}_ah100'
    assert str(selected.checkpoint) == f'{ARCHIVE}/models/{directory}/best.pt'
    assert manifest['checkpoint_selection'] == selected.checkpoint_selection == 'action'
    assert selected.selection.config.camera_names == cfg.camera_names == (
        ('d455', 'd405') if camera == 'dual' else ('d455',))
    assert cfg.force_dim == 6 and getattr(cfg, 'force_deadband_thresholds', None) is None
    assert 'force_preprocessing' not in manifest['data_contract']
    assert 'force_deadband_thresholds' not in manifest['data_contract']['config']
    assert manifest['policy_inputs'] == [*(f'RGB {n}' for n in cfg.camera_names), 'qpos_rad'] + (
        [] if kind == 'act' else ['sensor_wrench_history'])
    if kind != 'act':
        assert cfg.history_intervals == count
        assert cfg.history_period_ns == cfg.future_force_period_ns == ms * 1_000_000
        assert manifest['force_output']['endpoint_steps'] == count
        assert manifest['force_output']['nominal_samples_per_interval'] == ms // 10 * 3
    assert selected.selection.config.query_hz == hz and selected.selection.config.execute_hz == 100
    assert selected.selection.config.action_chunk_len == 100
    assert selected.selection.config.max_prediction_age_ms == 1000
    assert selected.options == reference.options
    assert selected.selection.config.limits == reference.selection.config.limits
    assert selected.selection.controller_baseline_json == reference.selection.controller_baseline_json
    assert selected.selection.config.goal == reference.selection.config.goal
    assert json.loads(selected.inference_json) == dict(contact_latent_mode='zero', deterministic_prior=True)
    monkeypatch.setattr(run_contact_controller, 'run_live', lambda *a, **kw: pytest.fail('device accessed'))
    assert run_robot.main(['--config', str(CONFIG), '--model', name, '--goal-id', 'x14y08',
                           '--query-hz', str(hz), '--seconds', '3']) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not preview['hardware_connected'] and not preview['commands_sent'] and not preview['hud']['started']
    assert preview['model_kind'] == kind and preview['checkpoint_sha256'] == manifest['checkpoint_sha256']
    assert CONFIG.read_bytes() == before


@pytest.mark.parametrize('number,kind,camera,count,ms,dropout', CASES)
@pytest.mark.parametrize('selection', ['force', 'moment'])
def test_unarchived_weights_fail_without_fallback(number, kind, camera, count, ms, dropout, selection):
    with pytest.raises(ValueError, match='not registered'):
        load_deployment_config(CONFIG, model_name(kind, camera, count, ms, dropout),
                               checkpoint_selection=selection)


def test_dropout_registration_has_twenty_independent_weights_and_keeps_previous_policies():
    registry = json.loads(DEFAULT_REGISTRY.read_text())['models']
    names = {model_name(kind, camera, count, ms, dropout)
             for _, kind, camera, count, ms, dropout in CASES}
    entries = [registry[name] for name in names]
    assert len(names) == len({e['checkpoint'] for e in entries}) == 20
    assert len({e['manifest'] for e in entries}) == 20
    for name in ('act_5points_d455_chunk100', 'contact_5points_d455_h4x50_f4x50_chunk100',
                 'motion_5points_dual_h20x10_f20x10_chunk100', 'act_htp_dual_chunk100'):
        assert '20261105_dropout' not in registry[name]['checkpoint']
