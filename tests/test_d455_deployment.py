"""Single-camera policy, freshness supervision and exact recording; no devices."""
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from force_aware_act.control.camera_input import camera_input_contract, save_input_snapshot
from force_aware_act.control.contracts import Feedback, ShadowConfig
from force_aware_act.control.deployment_config import ROOT, load_deployment_config
from force_aware_act.control.deployment_model import adapter_contract, manifest_camera_names
from force_aware_act.control.policy_input_recording import InputRecordingOptions, PolicyInputRecorder
from force_aware_act.control.runtime import ShadowController
from scripts.deployment import run_contact_controller, run_robot, shadow_sensor_readonly


CONFIG = ROOT/'configs/deployment/sessions/collection_stiffness.json'


def test_registered_model_selects_only_d455_and_keeps_common_robot_settings(capsys, monkeypatch):
    single = load_deployment_config(CONFIG, 'act_d455_chunk100')
    dual = load_deployment_config(CONFIG, 'act_chunk100')
    assert single.selection.config.camera_names == ('d455',)
    assert replace(single.selection.config, camera_names=('d455','d405')) == dual.selection.config
    assert single.options == dual.options
    assert single.options.ft_force_hard_n == (20.,20.,60.)
    assert single.selection.controller_baseline_json == dual.selection.controller_baseline_json
    assert single.checkpoint.name == 'best.pt' and single.checkpoint != dual.checkpoint
    assert single.selection.config.goal.goal_id == 'x14y08'
    monkeypatch.setattr(run_contact_controller, 'run_live',
                        lambda *a, **kw: pytest.fail('preview must never dispatch hardware'))
    assert run_robot.main(['--config',str(CONFIG),'--model','act_d455_chunk100',
                           '--goal-id','x14y08','--seconds','3']) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not preview['hardware_connected'] and not preview['commands_sent']
    assert preview['policy_inputs'] == ['RGB d455','qpos_rad']
    assert preview['camera_input']['camera_names'] == ['d455']
    assert preview['camera_input']['rotation_degrees'] == {'d455':0}
    assert preview['goal_selection']['config']['camera_names'] == ['d455']
    assert preview['input_recording']['camera_names'] == ['d455']
    assert preview['deployment_configuration']['input_recording']['camera_names'] == ['d455']
    assert preview['model_manifest']['action_chunk_len'] == 100


@pytest.mark.parametrize('names', [[],['d405'],['d455','d455'],['d405','d455'],
                                  ['d455','typo'],'d455'])
def test_invalid_or_unsupported_deployment_camera_layout_is_rejected(names):
    with pytest.raises(ValueError): ShadowConfig(camera_names=names)
    with pytest.raises(ValueError): camera_input_contract(names)


def test_manifest_camera_order_cannot_disagree_or_be_overridden_in_common_execution(tmp_path):
    manifest = json.loads((ROOT/'configs/deployment/models/act_sensor55_d455_ah100_seed0.json').read_text())
    assert manifest_camera_names(manifest) == ('d455',)
    manifest['data_contract']['config']['camera_names'] = ['d455','d405']
    with pytest.raises(ValueError, match='camera order'): manifest_camera_names(manifest)
    payload = json.loads(CONFIG.read_text())
    payload['execution']['camera_names'] = ['d455','d405']
    p = tmp_path/'session.json'; p.write_text(json.dumps(payload))
    args = SimpleNamespace(execution_config=p, query_hz=None)
    with pytest.raises(ValueError, match='cannot override'):
        shadow_sensor_readonly.execution_config(args, 100, ('d455',))


def feedback(ns):
    return Feedback(timestamp_ns=ns,frame_serial=ns//1_000_000+1,q_rad=(0.,)*7,
                    dq_rad_s=(0.,)*7,external_nm=(0.,)*7,force_timestamp_ns=ns,
                    bias_valid=True,context='fixed-test-context')


def core(names):
    c = ShadowController(ShadowConfig(camera_names=names), 0, 'single-test')
    c.feedback(feedback(0),0)
    c.camera('d455',0,0)
    c.prediction(np.zeros((100,7)),query_id=1,start_ns=0,observed_ns=0,
                 available_ns=0,now_ns=0,run_id='single-test')
    return c


def test_d455_alone_starts_single_model_but_dual_still_waits_for_d405():
    single = core(('d455',))
    assert single.tick(0)['state'] == 'RUNNING_SHADOW'
    dual = core(('d455','d405'))
    assert dual.tick(0)['state'] == 'WAITING'
    dual.feedback(feedback(10_000_000),10_000_000)
    dual.camera('d405',10_000_000,10_000_000)
    assert dual.tick(10_000_000)['state'] == 'RUNNING_SHADOW'


def test_single_camera_still_aborts_on_d455_timeout_and_rejects_unselected_feed():
    c = core(('d455',)); c.tick(0)
    # Fresh feedback isolates image-age supervision from feedback-gap protection.
    for ns in range(10_000_000,111_000_000,10_000_000):
        c.feedback(feedback(ns),ns)
    row = c.tick(110_000_000)
    assert row['state'] == 'ABORTED_SHADOW'
    assert c.safety.first_fault['reason'] == 'camera_timeout'
    c = core(('d455',))
    c.camera('d405',0,0)
    assert c.safety.first_fault['reason'] == 'invalid_camera_timestamp'


def test_command_session_can_submit_with_only_d455_using_offline_journal_transport():
    import runpy
    from force_aware_act.control.command_session import CommandSession, SessionOptions
    helpers = runpy.run_path(str(ROOT/'tests/test_command_session.py'))
    selected = load_deployment_config(CONFIG,'act_d455_chunk100').selection
    q = (np.array(selected.config.limits.joint_min_rad)+selected.config.limits.joint_max_rad)/2
    transport = helpers['JournalTransport'](q)
    assert transport.hardware is False
    session = CommandSession(selected,SessionOptions(),transport,run_id='single-session',origin_ns=0,
                             enable_control=True,operator_confirmed_no_contact=True)
    for t in range(0,3_510_000_000,10_000_000):
        session.feedback(transport.row(t),t); session.poll(t)
        if session.state == 'READY': break
    assert session.state == 'READY'
    session.camera('d455',t,t)
    session.prediction(np.tile(q+.001,(100,1)),query_id=1,start_ns=t,observed_ns=t,
                       available_ns=t,now_ns=t,run_id='single-session')
    row = session.tick(t,t)
    assert row['submission'] == 'submitted' and not row['commands_sent']
    assert session.state == 'RUNNING' and set(session.core.camera_ns) == {'d455'}


def test_single_camera_contract_survives_process_json_and_readonly_execution():
    cfg = ShadowConfig(camera_names=['d455'],action_chunk_len=100)
    assert ShadowConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    assert cfg.readiness()['required_camera_names'] == ['d455']
    args = SimpleNamespace(execution_config=CONFIG,query_hz=100)
    resolved = shadow_sensor_readonly.execution_config(args,100,('d455',))
    assert resolved.camera_names == ('d455',) and resolved.max_prediction_age_ms == 1000.


def test_single_camera_snapshots_and_opt_in_recording_save_exact_input(tmp_path):
    rgb = np.zeros((480,640,3),np.uint8); rgb[0,0] = [11,22,33]
    obs = SimpleNamespace(images=(rgb,),image_timestamps_ns=(980_000_000,),anchor_ns=1_000_000_000,
                          qpos=np.zeros(7),state_timestamp_ns=999_000_000)
    first = run_contact_controller.save_first_policy_input(tmp_path,obs,recording_enabled=True,
                                                         camera_names=('d455',))
    assert set(first['metadata']['images']) == {'d455'}
    assert not (tmp_path/'first_policy_input/d405_rgb.png').exists()
    with pytest.raises(ValueError): save_input_snapshot(tmp_path/'wrong',obs)
    recorder = PolicyInputRecorder(InputRecordingOptions(enabled=True),camera_names=('d455',))
    recorder.note_state(979_000_000,979_000_000,[0.]*7)
    assert recorder.capture(obs,query_id=1,observed_monotonic_ns=1_000_000_000)
    report = recorder.save(tmp_path/'sequence',clock_offset_ns=0)
    assert report['valid_camera_joint_state_matches'] == 1
    row = json.loads((tmp_path/'sequence/index.jsonl').read_text())
    assert set(row['images']) == {'d455'} and set(row['image_joint_states']) == {'d455'}
    np.testing.assert_array_equal(Image.open(tmp_path/'sequence'/row['directory']/'d455_rgb.png'),rgb)
    assert recorder.options.plan(('d455',))['max_retained_rgb_bytes'] == 256*480*640*3


def test_strict_single_camera_checkpoint_load_and_inference_never_need_wrist_or_force():
    from force_aware_act.inference.real_robot import RealRobotPolicyAdapter, RealRobotObservationBuffer
    from force_aware_act.real_robot.config import RealRobotDataConfig, WRENCH_UNITS
    from force_aware_act.real_robot.training import make_model_config, build_model
    cfg = RealRobotDataConfig(camera_names=('d455',),image_height=32,image_width=32,
        force_representation='end_effector_wrench6',wrench_component_units=WRENCH_UNITS,
        wrench_frame='right_ft_measurement',force_std_floor=(.01,.01,.01,.001,.001,.001))
    mc = make_model_config('act',cfg,compact=True,chunk_len=100,pretrained=False)
    model = build_model('act',asdict(mc),initialize_pretrained=False)
    checkpoint = dict(format_version='real_robot_training_v1',model_kind='act',model_config=asdict(mc),
        data_config=cfg.to_dict(),data_contract=cfg.contract_dict(),model_state=model.state_dict(),
        normalization={f'{key}_{suffix}':[v]*7 for key in ('qpos','action')
                       for suffix,v in [('mean',1.),('std',2.)]})
    adapter = RealRobotPolicyAdapter.from_checkpoint(checkpoint)
    buffer = RealRobotObservationBuffer(cfg)
    buffer.append_state(1_000_000_000,np.full(7,3.))
    buffer.append_image('d455',1_000_000_000,np.zeros((32,32,3),np.uint8))
    inputs = adapter.prepare_observation(buffer,1_000_000_000)
    assert inputs.images.shape == (1,1,3,32,32)
    assert inputs.online_force_intervals is None
    np.testing.assert_allclose(inputs.qpos.numpy(),np.ones((1,7)))
    output = adapter.predict_prepared(inputs)
    assert output['pred_action'].shape == (100,7) and np.isfinite(output['pred_action']).all()
    assert adapter_contract(adapter)['data_contract']['camera_names'] == ['d455']
    with pytest.raises(ValueError,match='matching camera count'):
        RealRobotPolicyAdapter(model,model_kind='act',normalization=checkpoint['normalization'],
                              data_config=replace(cfg,camera_names=('d455','d405')),
                              data_contract=replace(cfg,camera_names=('d455','d405')).contract_dict())
