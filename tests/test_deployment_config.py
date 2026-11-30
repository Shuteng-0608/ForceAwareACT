"""Shared robot settings and model selection; no SDK, camera, GPU or motion."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from force_aware_act.control.deployment_config import DEFAULT_REGISTRY, ROOT, load_deployment_config
from scripts.deployment import run_robot


CONFIG = ROOT / 'configs/deployment/sessions/low_stiffness.json'


def editable_config(tmp_path):
    data = json.loads(CONFIG.read_text())
    # Relative paths belong to the source file, never the caller's CWD.
    for section, keys in (('robot', ('sdk', 'transport')),
                          ('session', ('ft_calibration_file', 'ft_compensation_library')),
                          ('hud', ('config',)), ('run', ('reports_dir',))):
        for key in keys:
            data[section][key] = str((CONFIG.parent / data[section][key]).resolve())
    data['goals'] = {k:(v if k == '_comments' else str((CONFIG.parent / v).resolve()))
                     for k,v in data['goals'].items()}
    path = tmp_path/'session.json'
    path.write_text(json.dumps(data))
    return path, data


def test_models_share_identical_robot_safety_goal_and_session_settings():
    act = load_deployment_config(CONFIG, 'act')
    contact = load_deployment_config(CONFIG, 'contact')
    assert act.selection.config == contact.selection.config
    assert act.selection.controller_baseline_json == contact.selection.controller_baseline_json
    assert act.options == contact.options
    assert act.selection.config.limits.torque_soft_nm == (17.5,6.5,5.,11.,5.,6.5,5.)
    assert act.selection.config.limits.torque_hard_nm == (20.,6.75,5.5,12.,5.,7.,5.)
    assert act.options.ft_force_hard_n == (20.,20.,60.)
    assert act.options.ft_torque_hard_nm == (1.15,2.55,.24)
    assert act.policy_kind == 'act' and contact.policy_kind == 'contact'
    assert act.checkpoint != contact.checkpoint
    assert act.selection.config.action_chunk_len == contact.selection.config.action_chunk_len == 20
    assert act.options.servo_off_on_fault and not act.options.allow_hardware
    assert act.selection.selection_method == 'deployment_session'


@pytest.mark.parametrize('filename', ['low_stiffness.json','collection_stiffness.json'])
def test_each_editable_preset_loads_its_actual_controller_values(filename):
    path = CONFIG.with_name(filename)
    configured = json.loads(path.read_text())['controller']
    selected = load_deployment_config(path, 'act')
    baseline = json.loads(selected.selection.controller_baseline_json)
    assert baseline['joint_stiffness_nm_per_degree'] == configured['right_joint_stiffness']
    assert baseline['joint_damping_ratio'] == configured['right_joint_damping']
    for key in ('velocity_ratio_percent','acceleration_ratio_percent'):
        assert baseline[key] == configured[key]


def test_edits_need_no_manifest_update_and_snapshot_is_detached(tmp_path, monkeypatch):
    path, data = editable_config(tmp_path)
    data['controller']['right_joint_stiffness'] = [3.]*7
    path.write_text(json.dumps(data))
    monkeypatch.chdir(tmp_path)
    resolved = load_deployment_config(path, 'act')
    assert json.loads(resolved.selection.controller_baseline_json)['joint_stiffness_nm_per_degree'] == [3.]*7
    before = resolved.snapshot()
    path.write_text('{}')
    modified = resolved.snapshot()
    modified['configuration']['controller']['right_joint_stiffness'][0] = 999
    assert resolved.snapshot() == before
    assert before['session'] == json.loads(json.dumps(asdict(resolved.options)))


def test_preview_uses_selected_model_and_cannot_start_devices(capsys, monkeypatch):
    from scripts.deployment import run_contact_controller as shared
    def forbidden(*args, **kwargs):
        pytest.fail('device initialization reached from preview')
    monkeypatch.setattr(shared, 'run_live', forbidden)
    for name in ('act', 'contact'):
        assert run_robot.main(['--config',str(CONFIG),'--model',name]) == 0
        preview = json.loads(capsys.readouterr().out)
        assert preview['model_kind'] == name
        assert not preview['hardware_connected'] and not preview['commands_sent']
        assert not preview['hud']['started']
        assert preview['deployment_configuration']['model_name'] == name
        assert preview['goal_selection']['controller_baseline']['velocity_ratio_percent'] == 10
        assert preview['model_inference'] == {'contact_latent_mode':'zero','deterministic_prior':True}


def test_enabled_dispatch_passes_exact_common_parameters_without_sdk(tmp_path, monkeypatch, capsys):
    from scripts.deployment import run_contact_controller as shared
    path, data = editable_config(tmp_path)
    data['session']['allow_hardware'] = True
    path.write_text(json.dumps(data))
    calls = []
    def journal(args, selected, options, *, policy_kind):
        assert options.allow_hardware and options.servo_off_on_fault
        assert options.ft_torque_hard_nm == (1.15,2.55,.24)
        assert not args.output.exists()
        assert args.deployment_snapshot['configuration'] == data
        assert args.model_inference['deterministic_prior']
        calls.append((args.output, selected.config, selected.controller_baseline_json))
        return 0
    monkeypatch.setattr(shared, 'run_live', journal)
    for model in ('act','contact'):
        assert run_robot.main(['--config',str(path),'--model',model,'--enable-control',
                              '--operator-confirmed-no-contact','--seconds','3']) == 0
    assert calls[0][0] != calls[1][0]
    assert calls[0][1:] == calls[1][1:]
    assert capsys.readouterr().out.count('日志目录：') == 2


@pytest.mark.parametrize('flags', [[], ['--operator-confirmed-no-contact']])
def test_hardware_disabled_config_rejected_before_dispatch(flags, monkeypatch):
    from scripts.deployment import run_contact_controller as shared
    monkeypatch.setattr(shared, 'run_live', lambda *a,**k: pytest.fail('hardware disabled'))
    with pytest.raises(SystemExit):
        run_robot.main(['--config',str(CONFIG),'--model','act','--enable-control',*flags])


@pytest.mark.parametrize('section,key,value', [
    ('controller','right_joint_stiffness',[2.]*6),
    ('controller','velocity_ratio_percent',101),
    ('controller','right_joint_damping',[0.]*7),
    ('execution','query_hz',75),
    ('session','servo_off_on_fault',False),
    ('session','ft_force_hard_n',None),
    ('run','seconds',float('nan')),
])
def test_invalid_common_settings_fail_without_devices(tmp_path, section, key, value):
    path, data = editable_config(tmp_path)
    data[section][key] = value
    path.write_text(json.dumps(data))
    with pytest.raises((ValueError,TypeError)):
        load_deployment_config(path, 'act')


def test_unknown_fields_and_unknown_goal_are_not_silently_ignored(tmp_path):
    path, data = editable_config(tmp_path)
    data['controller']['right_joint_stiffnes'] = [12.]*7
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='controller requires exactly'):
        load_deployment_config(path, 'act')
    with pytest.raises(ValueError,match='unknown goal-id'):
        load_deployment_config(CONFIG, 'act', goal_id='x13y07')
    with pytest.raises(ValueError,match='unknown model'):
        load_deployment_config(CONFIG, 'missing')


def test_model_registry_controls_inference_mode_not_robot_parameters(tmp_path, capsys):
    registry = json.loads(DEFAULT_REGISTRY.read_text())
    for entry in registry['models'].values():
        for field in ('manifest','checkpoint'):
            entry[field] = str((DEFAULT_REGISTRY.parent/entry[field]).resolve())
    registry['models']['contact']['inference']['contact_latent_mode'] = 'prior'
    path = tmp_path/'models.json'
    path.write_text(json.dumps(registry))
    assert run_robot.main(['--config',str(CONFIG),'--model','contact','--model-registry',str(path)]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview['model_inference']['contact_latent_mode'] == 'prior'
    assert preview['goal_selection']['controller_baseline']['joint_stiffness_nm_per_degree'] == [2.5,2.5,2.5,2,1.5,1.2,1]
    registry['models']['act']['inference']['contact_latent_mode'] = 'prior'
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError,match='only supported by Contact'):
        load_deployment_config(CONFIG, 'act', registry_path=path)


@pytest.mark.parametrize('flags', [['--seconds','11'], ['--seconds','nan'],
                                  ['--seconds','4','--prepare-only']])
def test_run_limits_are_checked_before_dispatch(flags):
    with pytest.raises(SystemExit):
        run_robot.main(['--config',str(CONFIG),'--model','act',*flags])


def test_documentation_is_ignored_but_preserved_in_snapshot(tmp_path):
    annotated = load_deployment_config(CONFIG, 'act')
    path, data = editable_config(tmp_path)
    data.pop('_comments')
    for section in ('goals','robot','controller','execution','limits','session','hud','run'):
        data[section].pop('_comments')
    path.write_text(json.dumps(data))
    plain = load_deployment_config(path, 'act')
    assert annotated.selection.config == plain.selection.config
    assert annotated.selection.controller_baseline_json == plain.selection.controller_baseline_json
    assert annotated.options == plain.options
    assert annotated.snapshot()['configuration']['execution']['_comments']['aggregation']
    assert '_comments' not in annotated.selection.config.to_dict()
    assert json.loads(annotated.inference_json) == {'contact_latent_mode':'zero','deterministic_prior':True}


@pytest.mark.parametrize('mode', ['recency','official','newest'])
def test_all_documented_aggregation_modes_load_with_comments(tmp_path, mode):
    path, data = editable_config(tmp_path)
    data['execution']['aggregation'] = mode
    path.write_text(json.dumps(data))
    resolved = load_deployment_config(path, 'act')
    assert resolved.selection.config.aggregation == mode


def test_comment_support_does_not_hide_unknown_execution_parameters(tmp_path):
    path, data = editable_config(tmp_path)
    data['execution']['_decay_ms'] = 80
    path.write_text(json.dumps(data))
    with pytest.raises(TypeError,match='_decay_ms'):
        load_deployment_config(path, 'act')


def test_act_100hz_keeps_the_100hz_action_horizon_and_other_settings(tmp_path, capsys):
    path,data=editable_config(tmp_path)
    original=load_deployment_config(path,'act')
    data['execution']['query_hz']=100
    path.write_text(json.dumps(data))
    resolved=load_deployment_config(path,'act')
    assert resolved.selection.config.query_period_ns==10_000_000
    assert resolved.selection.config.execute_hz==100
    assert resolved.selection.config.action_chunk_len==20
    assert resolved.selection.config.limits==original.selection.config.limits
    assert resolved.options==original.options
    assert run_robot.main(['--config',str(path),'--model','act'])==0
    preview=json.loads(capsys.readouterr().out)
    assert '100Hz inference / 100Hz aggregation and guarded target submission' in preview['sequence']
    contact=load_deployment_config(path,'contact')
    assert contact.selection.config.query_hz==100
    assert contact.selection.config.execute_hz==100
    assert contact.options==resolved.options


def test_joint_torque_switch_is_recorded_and_keeps_sensor_and_motion_guards(tmp_path,capsys):
    path,data=editable_config(tmp_path)
    before=load_deployment_config(path,'act')
    data['limits']['joint_external_torque_protection_enabled']=False
    path.write_text(json.dumps(data))
    selected=load_deployment_config(path,'act')
    expected=before.selection.config.to_dict()
    expected['limits']['joint_external_torque_protection_enabled']=False
    assert selected.selection.config.to_dict()==expected
    assert selected.options==before.options
    assert selected.options.ft_force_hard_n==(20.,20.,60.)
    assert selected.options.ft_torque_hard_nm==(1.15,2.55,.24)
    assert run_robot.main(['--config',str(path),'--model','act'])==0
    preview=json.loads(capsys.readouterr().out)
    assert not preview['hardware_connected'] and not preview['external_torque_safety_enabled']
    assert preview['deployment_configuration']['execution']['limits']['joint_external_torque_protection_enabled'] is False


@pytest.mark.parametrize('model', ['act','contact'])
@pytest.mark.parametrize('overrides', [
    {'aggregation':'official','official_decay':.05,'query_hz':100},
    {'aggregation':'official','official_decay':0.},
    {'aggregation':'official','official_decay':-.05},
    {'aggregation':'recency','decay_ms':120.},
    {'aggregation':'newest'},
    {'official_decay':.05,'decay_ms':40.},
])
def test_execution_overrides_preserve_shared_file_safety_and_original_snapshot(tmp_path,model,overrides):
    path,data=editable_config(tmp_path)
    before=path.read_bytes()
    original=load_deployment_config(path,model)
    resolved=load_deployment_config(path,model,**overrides)
    expected=original.selection.config.to_dict()
    expected.update(overrides)
    assert resolved.selection.config.to_dict()==expected
    assert resolved.options==original.options
    assert resolved.selection.controller_baseline_json==original.selection.controller_baseline_json
    assert resolved.snapshot()['configuration']==data
    assert resolved.snapshot()['config_sha256']==original.snapshot()['config_sha256']
    assert resolved.snapshot()['overrides']==overrides
    assert resolved.snapshot()['execution']==json.loads(json.dumps(expected))
    assert path.read_bytes()==before


@pytest.mark.parametrize('overrides,match', [
    ({'aggregation':'invalid'},'aggregation'),
    ({'aggregation':True},'aggregation'),
    ({'official_decay':float('nan')},'official_decay'),
    ({'official_decay':float('inf')},'official_decay'),
    ({'official_decay':-float('inf')},'official_decay'),
    ({'official_decay':True},'official_decay'),
    ({'official_decay':'0.05'},'official_decay'),
    ({'decay_ms':0},'decay_ms'),
    ({'decay_ms':-1},'decay_ms'),
    ({'decay_ms':float('nan')},'decay_ms'),
    ({'decay_ms':float('inf')},'decay_ms'),
    ({'decay_ms':False},'decay_ms'),
])
def test_invalid_execution_overrides_are_rejected(overrides,match):
    with pytest.raises(ValueError,match=match):
        load_deployment_config(CONFIG,'contact',**overrides)


@pytest.mark.parametrize('mode,k,decay_ms', [
    ('official',.05,80.), ('official',0.,80.), ('official',-.05,80.),
    ('recency',.05,120.), ('newest',.05,80.),
])
def test_cli_execution_overrides_reach_disabled_preview_without_devices(mode,k,decay_ms,capsys,monkeypatch):
    from scripts.deployment import run_contact_controller as shared
    monkeypatch.setattr(shared,'run_live',lambda *a,**kw:pytest.fail('hardware reached from preview'))
    assert run_robot.main(['--config',str(CONFIG),'--model','contact','--query-hz','100',
                          '--aggregation',mode,'--official-decay',str(k),
                          '--decay-ms',str(decay_ms)])==0
    result=json.loads(capsys.readouterr().out)
    execution=result['goal_selection']['config']
    assert execution['aggregation']==mode and execution['official_decay']==k
    assert execution['decay_ms']==decay_ms and execution['query_hz']==100
    assert not result['hardware_connected'] and not result['commands_sent']
    assert result['deployment_configuration']['overrides']==dict(
        query_hz=100,aggregation=mode,official_decay=k,decay_ms=decay_ms)


@pytest.mark.parametrize('flags', [
    ['--aggregation','invalid'], ['--official-decay=nan'], ['--official-decay=inf'],
    ['--official-decay=-inf'], ['--decay-ms=0'], ['--decay-ms=-1'], ['--decay-ms=nan'],
])
def test_invalid_cli_execution_overrides_fail_before_dispatch(flags,monkeypatch):
    from scripts.deployment import run_contact_controller as shared
    monkeypatch.setattr(shared,'run_live',lambda *a,**kw:pytest.fail('invalid override reached hardware'))
    with pytest.raises(SystemExit):
        run_robot.main(['--config',str(CONFIG),'--model','contact',*flags])


def test_cli_enabled_dispatch_keeps_overrides_without_writing_config(tmp_path,monkeypatch):
    from scripts.deployment import run_contact_controller as shared
    path,data=editable_config(tmp_path)
    data['session']['allow_hardware']=True
    path.write_text(json.dumps(data));before=path.read_bytes()
    calls=[]
    def journal(args,selected,options,*,policy_kind):
        assert selected.config.aggregation=='official' and selected.config.official_decay==.05
        assert selected.config.query_hz==100
        assert args.deployment_snapshot['overrides']==dict(query_hz=100,aggregation='official',official_decay=.05)
        assert args.deployment_snapshot['configuration']==data
        assert options.ft_force_hard_n==(20.,20.,60.)
        calls.append(policy_kind)
        return 0
    monkeypatch.setattr(shared,'run_live',journal)
    assert run_robot.main(['--config',str(path),'--model','contact','--query-hz','100',
                          '--aggregation','official','--official-decay','0.05','--seconds','3',
                          '--enable-control','--operator-confirmed-no-contact'])==0
    assert calls==['contact'] and path.read_bytes()==before
