"""Manual completion and terminal signals use the normal verified stop path."""
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import pytest

from force_aware_act.control.command_session import CommandSession, SessionOptions
from force_aware_act.control.deployment_config import ROOT, load_deployment_config
from force_aware_act.control.execution import TemporalExecutor, ActionUnavailable
from force_aware_act.control.supervision import GoalMonitor
from scripts.deployment import run_robot
from tests.test_command_session import JournalTransport, nominal_tick

CONFIG = ROOT / 'configs/deployment/sessions/wipe_whiteboard.json'
WWB55_NAMES = [
    f'{kind}_wwb_{cameras}' + ('_h20x10_f20x10' if kind == 'contact' else '')
    + f'_chunk{chunk}_seed{seed}'
    for cameras, chunk, seed in (
        ('dual', 100, 0), ('dual', 200, 0), ('d455', 100, 0),
        ('dual', 100, 1), ('dual', 100, 2), ('dual', 100, 3), ('dual', 100, 4), ('dual', 100, 5),
    )
    for kind in ('act', 'contact')
]
WWB50_NAMES = [
    name
    for seed in range(6)
    for name in (f'act_wwb50_dual_chunk100_seed{seed}',
                 f'contact_wwb50_dual_h20x10_f20x10_chunk100_seed{seed}')
]
LOW_FORCE50_LIBRARY = 'wipe_whiteboard_low_force50_dual_chunk100_seed0_20261119_v1'
LOW_FORCE50_NAMES = [
    'act_wwb_low_force50_dual_chunk100_seed0',
    'contact_wwb_low_force50_dual_h20x10_f20x10_chunk100_seed0',
]
NAMES = WWB55_NAMES + WWB50_NAMES + LOW_FORCE50_NAMES
OLD_NAMES = [
    f'{kind}_wipe_dual' + ('_h20x10_f20x10' if kind == 'contact' else '')
    + f'_chunk100_fair_seed{seed}'
    for seed in (0, 1) for kind in ('act', 'contact')
]


@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('hz', [50, 100])
def test_shared_manual_configuration_has_no_geometric_goal_or_automatic_completion(name, hz):
    deployment = load_deployment_config(CONFIG, name, query_hz=hz)
    reference = load_deployment_config(CONFIG, NAMES[0])
    selected = deployment.selection.to_dict()
    assert selected['goal_id'] is selected['target_position_m'] is selected['config_path'] is None
    assert selected['completion_mode'] == 'manual'
    assert deployment.selection.config.goal.kind == 'disabled'
    assert deployment.options == reference.options == SessionOptions.read(CONFIG)
    assert deployment.selection.config.limits == reference.selection.config.limits
    assert deployment.selection.controller_baseline_json == reference.selection.controller_baseline_json
    assert deployment.selection.config.query_hz == hz
    assert deployment.selection.config.execute_hz == 100
    horizon = 200 if 'chunk200' in name else 100
    assert deployment.selection.config.action_chunk_len == horizon
    assert deployment.selection.config.max_prediction_age_ms == horizon * 10
    monitor = GoalMonitor(deployment.selection.config.goal)
    # Disabled geometry does not need feedback or FK and never completes itself.
    assert monitor.update(None, 10**15, None)['status'] == 'MANUAL'


@pytest.mark.parametrize('name', OLD_NAMES)
def test_retired_wwb_aliases_cannot_silently_select_old_checkpoints(name):
    with pytest.raises(ValueError, match='unknown model'):
        load_deployment_config(CONFIG, name)


@pytest.mark.parametrize('name', NAMES)
def test_wwb_registration_keeps_checkpoint_identity_and_force_horizon_separate(name):
    deployment = load_deployment_config(CONFIG, name)
    manifest = json.loads(deployment.model_manifest_json)
    horizon = 200 if 'chunk200' in name else 100
    seed = int(name.rsplit('_seed', 1)[1])
    kind = manifest['model_kind']
    single_camera = '_d455_' in name
    five_positions = name in WWB50_NAMES
    camera_names = ['d455'] if single_camera else ['d455', 'd405']
    if name in LOW_FORCE50_NAMES:
        assert manifest['dataset'] == 'wipe-whiteboard-low-force-50'
        assert deployment.checkpoint.parents[2].name == LOW_FORCE50_LIBRARY
    elif five_positions:
        assert manifest['dataset'] == 'wipe-whiteboard-5positions-50'
        assert deployment.checkpoint.parents[2].name == 'wwb50_5positions_dual_chunk100_seeds0123_20261120_v1'
    else:
        assert manifest['dataset'] == 'wipe-whiteboard-55'
        if single_camera:
            assert deployment.checkpoint.parents[2].name == 'wipe_whiteboard55_d455_chunk100_seed0_20261118_v1'
        else:
            assert 'wipe_whiteboard55_dual' in str(deployment.checkpoint)
            if seed > 0:
                assert deployment.checkpoint.parents[2].name == f'seed{seed}'
    assert manifest['training_seed'] == seed
    assert manifest['model_config']['chunk_len'] == horizon
    assert manifest['data_contract']['camera_names'] == camera_names
    assert deployment.selection.config.camera_names == tuple(camera_names)
    assert manifest['data_contract']['force_axes'] == ['Fx','Fy','Fz','Tx','Ty','Tz']
    assert manifest['force_frame'] == 'right_ft_measurement'
    assert manifest['data_contract']['force_coordinate_frame'] == 'right_ft_measurement'
    assert str(deployment.checkpoint).endswith(f'runs/{kind}_seed{seed}/best.pt')
    assert 'wipe_whiteboard_dual_fair_60' not in str(deployment.checkpoint)
    if kind == 'contact':
        assert manifest['model_config']['force_prediction_steps'] == 20
        assert manifest['model_config']['force_window_len'] == 20
        assert manifest['data_contract']['config']['history_duration_s'] == .2
    else:
        assert kind == 'act'
    assert json.loads(deployment.inference_json) == dict(contact_latent_mode='zero', deterministic_prior=True)


@pytest.mark.parametrize('hz', [50,100])
def test_wwb_contact_two_second_actions_keep_their_100hz_indices(hz):
    deployment = load_deployment_config(CONFIG, 'contact_wwb_dual_h20x10_f20x10_chunk200_seed0', query_hz=hz)
    executor = TemporalExecutor(0, 'wwb200', deployment.selection.config)
    actions = np.tile(np.array([-1.9,-1.57,1.57,-1.9,0,0,0]), (200,1))
    actions += np.arange(200)[:,None] * .0001
    executor.submit(actions, query_id=1, start_ns=0, observed_ns=0,
                    available_ns=8_000_000, now_ns=8_000_000, run_id='wwb200')
    selected = executor.sample(1_990_000_000)
    assert selected['chunk_indices'] == [199]
    np.testing.assert_allclose(selected['action_rad'], actions[199])
    with pytest.raises(ActionUnavailable):
        executor.sample(2_000_000_000)


def test_manual_configuration_rejects_hole_override_and_other_task_weights():
    with pytest.raises(ValueError, match='does not accept'):
        load_deployment_config(CONFIG, NAMES[0], goal_id='x14y08')
    with pytest.raises(ValueError, match='task mismatch'):
        load_deployment_config(CONFIG, 'act_htp_dual_chunk100_fair_seed3')
    with pytest.raises(ValueError, match='task mismatch'):
        load_deployment_config(ROOT/'configs/deployment/sessions/hole_to_peg_25points.json', NAMES[0])


@pytest.mark.parametrize('name', NAMES)
def test_real_cli_preview_does_not_require_goal_or_connect_hardware(name):
    before = CONFIG.read_bytes()
    result = subprocess.run([sys.executable, 'scripts/deployment/run_robot.py',
        '--config', str(CONFIG), '--model', name, '--record-video'],
        cwd=ROOT, text=True, capture_output=True, check=True)
    preview = json.loads(result.stdout)
    camera_names = ['d455'] if '_d455_' in name else ['d455', 'd405']
    assert not preview['hardware_connected'] and not preview['commands_sent']
    assert preview['goal_selection']['completion_mode'] == 'manual'
    assert preview['hud']['started'] is False
    assert preview['camera_input']['camera_names'] == camera_names
    assert preview['camera_snapshots']['camera_names'] == camera_names
    assert preview['video_recording']['files'] == [f'video/{camera}.mp4' for camera in camera_names]
    assert preview['video_recording']['started'] is False
    assert CONFIG.read_bytes() == before


@pytest.mark.parametrize('reason', ['operator_interrupt', 'run_duration_elapsed', 'parent_stop'])
def test_manual_stop_and_time_limit_revoke_then_confirm_standstill_and_idle(reason):
    selected = load_deployment_config(CONFIG, NAMES[0]).selection
    q = (np.array(selected.config.limits.joint_min_rad)+selected.config.limits.joint_max_rad)/2
    transport = JournalTransport(q)
    session = CommandSession(selected, SessionOptions(servo_off_after_standstill=True, servo_off_on_fault=True),
        transport, run_id='nominal', origin_ns=0, enable_control=True, operator_confirmed_no_contact=True)
    for start in range(0, 3_510_000_000, 10_000_000):
        session.feedback(transport.row(start), start)
        session.poll(start)
        if session.state == 'READY':
            break
    assert session.state == 'READY' and session.core.goal.result['status'] == 'MANUAL'
    nominal_tick(session, transport, start+10_000_000, 1)
    session.stop(reason, start+20_000_000)
    assert transport.revoked and session.packet_counts['servo_off'] == 0
    for elapsed in range(30_000_000, 950_000_000, 10_000_000):
        now = start+elapsed
        session.feedback(transport.row(now), now)
        assert session.tick(now, now) is None
    report = session.report()
    assert report['state'] == 'SERVO_OFF_CONFIRMED' and report['outcome'] == 'ended'
    assert report['stop']['reason'] == reason
    assert report['control_packets_submitted']['target'] == 1
    assert report['control_packets_submitted']['servo_off'] == 1


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM])
def test_worker_receives_terminal_signal_and_finishes_stop_instead_of_raising(tmp_path, signum):
    # A real separate Python process receives the OS signal. Its journal
    # transport runs the production state machine and cannot access hardware.
    code = """
import json,multiprocessing as mp,sys,time
from pathlib import Path
sys.path.insert(0,'tests')
from test_command_session import prepared_session,nominal_tick
from force_aware_act.control import command_worker
import queue
session,transport,start=prepared_session(servo_off=True)
nominal_tick(session,transport,start+10_000_000,1)
event=mp.Event();reason=mp.RawValue('i',0)
command_worker.install_worker_stop_handlers(reason)
print('READY',flush=True)
deadline=time.monotonic()+10
while not reason.value and time.monotonic()<deadline:time.sleep(.001)
if not reason.value:raise RuntimeError('no signal received')
clock=[start+20_000_000]
command_worker.time.monotonic_ns=lambda:clock[0]
command_worker.time.sleep=lambda _:clock.__setitem__(0,clock[0]+10_000_000)
transport.read=lambda:transport.row(clock[0])
report=command_worker.run_loop(session,transport,queue.Queue(),queue.Queue(),event,mp.Event(),Path(sys.argv[1]),stop_reason=reason)
print(json.dumps(report),flush=True)
"""
    process = subprocess.Popen([sys.executable, '-u', '-c', code, str(tmp_path)], cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == 'READY'
        os.kill(process.pid, signum)
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 0, stderr
        report = json.loads(stdout)
        assert report['stop']['reason'] == 'operator_interrupt'
        assert report['state'] == 'SERVO_OFF_CONFIRMED' and not report['errors']
        assert not report['commands_sent'] and report['control_packets_submitted']['target'] == 1
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.mark.parametrize('answer,expected', [('y','completed'),('n','not_completed'),('','unmarked')])
def test_human_label_is_saved_after_confirmed_stop(tmp_path, monkeypatch, answer, expected):
    path = tmp_path/'report.json'
    before = dict(controller=dict(state='SERVO_OFF_CONFIRMED',outcome='ended'))
    path.write_text(json.dumps(before))
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda _: answer)
    run_robot.record_manual_result(tmp_path)
    report = json.loads(path.read_text())
    assert report['task_result']['status'] == expected
    assert report['controller'] == before['controller']


def test_label_prompt_cannot_precede_confirmed_stop(tmp_path, monkeypatch):
    path=tmp_path/'report.json'
    before=json.dumps(dict(controller=dict(state='STOP_UNCONFIRMED',outcome='ended')))
    path.write_text(before)
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda _: pytest.fail('stop is unconfirmed'))
    run_robot.record_manual_result(tmp_path)
    assert path.read_text() == before
