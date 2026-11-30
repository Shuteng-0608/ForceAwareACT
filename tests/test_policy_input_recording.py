"""Exact images, bounded sampling and causal per-image qpos; no hardware."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from force_aware_act.control.camera_input import prepare_camera_rgb
from force_aware_act.control.policy_input_recording import InputRecordingOptions, PolicyInputRecorder


def test_disabled_recording_also_skips_first_frame(tmp_path,monkeypatch):
    from scripts.deployment import run_contact_controller as shared
    monkeypatch.setattr(shared,'save_input_snapshot',lambda *a,**kw:pytest.fail('disabled image write'))
    output=tmp_path/'run'
    assert shared.save_first_policy_input(output,object(),recording_enabled=False)==dict(status='disabled')
    assert not output.exists()


def test_enabled_recording_still_saves_first_frame(tmp_path,monkeypatch):
    from scripts.deployment import run_contact_controller as shared
    calls=[];observation=object()
    def capture(path,obs):
        calls.append((path,obs));return dict(status='saved')
    monkeypatch.setattr(shared,'save_input_snapshot',capture)
    assert shared.save_first_policy_input(tmp_path,None,recording_enabled=True)==dict(status='no_prediction')
    assert not calls
    assert shared.save_first_policy_input(tmp_path,observation,recording_enabled=True)==dict(status='saved')
    assert calls==[(tmp_path/'first_policy_input',observation)]


def observation(anchor=1_000_000_000, *, near=False):
    rgb=np.zeros((480,640,3),dtype=np.uint8)
    rgb[0,0]=[12,23,34];rgb[-1,-1]=[45,56,67]
    q=np.deg2rad([-89.4,-85,93.7,-86.7,4.7,-2.5,3.6] if near else [-110,-90,90,-110,0,0,0])
    return SimpleNamespace(anchor_ns=anchor,images=(prepare_camera_rgb('d455',rgb),prepare_camera_rgb('d405',rgb)),
        image_timestamps_ns=(anchor-25_000_000,anchor-20_000_000),
        qpos=q,state_timestamp_ns=anchor-1_000_000)


def recorder(**kwargs):
    return PolicyInputRecorder(InputRecordingOptions(enabled=True,**kwargs))


def test_disabled_recording_does_not_create_files(tmp_path):
    r=PolicyInputRecorder(InputRecordingOptions())
    r.note_state(1,2,[0]*7)
    assert not r.due(1) and not r.capture(observation(),query_id=1,observed_monotonic_ns=1)
    assert r.save(tmp_path/'absent',clock_offset_ns=0)['status']=='disabled'
    assert not (tmp_path/'absent').exists()


def test_capture_retains_exact_observation_without_copy_encoding_fk_or_io(monkeypatch,tmp_path):
    r=recorder();obs=observation()
    monkeypatch.setattr(Image.Image,'save',lambda *a,**kw:pytest.fail('encoding during capture'))
    from force_aware_act.control import kinematics
    monkeypatch.setattr(kinematics,'right_flange_transform',lambda *a:pytest.fail('FK during capture'))
    assert r.capture(obs,query_id=1,observed_monotonic_ns=100)
    assert r._samples[0][2] is obs
    assert r._samples[0][2].images[1] is obs.images[1]
    assert not list(tmp_path.iterdir())


def test_sampling_is_completion_paced_and_capacity_is_bounded():
    r=recorder(max_samples=2);obs=observation()
    assert r.capture(obs,query_id=1,observed_monotonic_ns=1_000_000_000)
    assert not r.due(1_199_999_999)
    assert not r.capture(obs,query_id=2,observed_monotonic_ns=1_100_000_000)
    assert r.capture(obs,query_id=3,observed_monotonic_ns=1_200_000_000)
    assert not r.capture(obs,query_id=4,observed_monotonic_ns=1_400_000_000)
    assert r.captured_count==2 and r.capacity_skipped==1


def test_camera_state_matches_receive_time_causally_never_query_future_state(tmp_path):
    r=recorder();obs=observation()
    for ns,q in [(970_000_000,[1]*7),(978_000_000,[2]*7),(990_000_000,[3]*7)]:
        r.note_state(ns,ns+1_000_000,q)
    # A state with an earlier source time but unavailable until after the anchor.
    r.note_state(995_000_000,1_001_000_000,[4]*7)
    r.capture(obs,query_id=7,observed_monotonic_ns=100)
    result=r.save(tmp_path/'sequence',clock_offset_ns=999_999_900)
    row=json.loads((tmp_path/'sequence/index.jsonl').read_text())
    assert result['valid_camera_joint_state_matches']==2
    assert row['image_joint_states']['d455']['qpos_rad']==[1]*7
    assert row['image_joint_states']['d405']['qpos_rad']==[2]*7
    assert row['image_joint_states']['d455']['age_at_image_ms']==5
    np.testing.assert_array_equal(row['qpos_rad'],obs.qpos)
    assert row['query_id']==7 and row['anchor_ns']==obs.anchor_ns


def test_missing_old_or_unavailable_camera_joint_state_is_explicit(tmp_path):
    for label,ns,available in [('old',900_000_000,901_000_000),('future',990_000_000,991_000_000),
                                ('not_available',970_000_000,1_001_000_000)]:
        r=recorder();r.note_state(ns,available,[0]*7)
        r.capture(observation(),query_id=1,observed_monotonic_ns=1)
        r.save(tmp_path/label,clock_offset_ns=0)
        row=json.loads((tmp_path/label/'index.jsonl').read_text())
        assert not row['image_joint_states']['d455']['valid']


def test_lossless_png_exact_qpos_query_link_and_no_second_wrist_rotation(tmp_path):
    r=recorder();obs=observation(near=True)
    r.capture(obs,query_id=101,observed_monotonic_ns=5_000_000_000)
    saved=r.save(tmp_path/'recording',clock_offset_ns=-4_000_000_000)
    assert saved['near_hole_samples']==1
    row=json.loads((tmp_path/'recording/index.jsonl').read_text())
    folder=tmp_path/'recording'/row['directory']
    metadata=json.loads((folder/'metadata.json').read_text())
    assert metadata==row and row['relative_time_s']==0
    assert row['near_hole'] and row['flange_position_base_mm'][0]>=420
    for name,expected in zip(('d455','d405'),obs.images):
        actual=np.asarray(Image.open(folder/row['images'][name]['file']))
        np.testing.assert_array_equal(actual,expected)
        assert hashlib.sha256(actual.tobytes()).hexdigest()==row['images'][name]['rgb_sha256']
    assert row['camera_input']['rotation_degrees']=={'d455':0,'d405':180}
    manifest=json.loads((tmp_path/'recording/manifest.json').read_text())
    assert manifest['status']=='saved' and manifest['saved_samples']==1
    with pytest.raises(FileExistsError):r.save(tmp_path/'recording',clock_offset_ns=0)


def test_start_and_hole_frames_are_both_saved_and_labeled(tmp_path):
    r=recorder()
    r.capture(observation(),query_id=1,observed_monotonic_ns=1_000_000_000)
    r.capture(observation(1_200_000_000,near=True),query_id=21,observed_monotonic_ns=1_200_000_000)
    r.save(tmp_path/'both',clock_offset_ns=0)
    rows=[json.loads(s) for s in (tmp_path/'both/index.jsonl').read_text().splitlines()]
    assert [row['near_hole'] for row in rows]==[False,True]
    assert rows[1]['relative_time_s']==.2


@pytest.mark.parametrize('settings',[{'enabled':1},{'hz':0},{'hz':11},{'max_samples':0},
    {'max_samples':513},{'near_hole_x_mm':float('nan')},{'enabledd':True}])
def test_invalid_options_are_rejected(settings):
    with pytest.raises(ValueError):InputRecordingOptions.from_dict(settings)


def test_duration_capacity_checks_and_state_history_bound():
    InputRecordingOptions(enabled=True).validate_duration(45)
    with pytest.raises(ValueError,match='capacity'):InputRecordingOptions(enabled=True,max_samples=20).validate_duration(45)
    r=recorder()
    for ns in range(1,301):r.note_state(ns,ns,[0]*7)
    assert len(r._states)==256


def test_future_or_reversed_samples_are_rejected():
    r=recorder();obs=observation();obs.state_timestamp_ns=obs.anchor_ns+1
    with pytest.raises(ValueError,match='future'):r.capture(obs,query_id=1,observed_monotonic_ns=100)
    r=recorder();r.capture(observation(),query_id=1,observed_monotonic_ns=100)
    with pytest.raises(ValueError,match='advance'):r.capture(observation(),query_id=1,observed_monotonic_ns=200_000_100)


def test_real_observation_buffer_snapshot_survives_future_received_inputs(tmp_path):
    from force_aware_act.inference.real_robot import RealRobotObservationBuffer
    cfg=SimpleNamespace(camera_names=('d455','d405'),history_intervals=1,max_samples_per_interval=1,
        state_max_age_ns=20_000_000,camera_max_age_ns=100_000_000,history_duration_s=.2,force_dim=6,
        image_height=480,image_width=640)
    buffer=RealRobotObservationBuffer(cfg)
    q=np.arange(7,dtype=np.float32)/10
    raw=np.zeros((480,640,3),dtype=np.uint8);raw[0,0]=[11,22,33]
    buffer.append_state(999_000_000,q)
    for name in cfg.camera_names:buffer.append_image(name,980_000_000,raw)
    obs=buffer.observation_at(1_000_000_000)
    r=recorder();r.capture(obs,query_id=1,observed_monotonic_ns=100)
    q[:]=99;raw[:]=255
    buffer.append_state(1_001_000_000,q)
    for name in cfg.camera_names:buffer.append_image(name,1_001_000_000,raw)
    r.save(tmp_path/'sequence',clock_offset_ns=0)
    row=json.loads((tmp_path/'sequence/index.jsonl').read_text())
    np.testing.assert_allclose(row['qpos_rad'],np.arange(7)/10,rtol=1e-6)
    assert np.asarray(Image.open(tmp_path/'sequence'/row['directory']/'d455_rgb.png'))[0,0].tolist()==[11,22,33]
