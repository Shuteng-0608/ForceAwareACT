"""Fresh before/after photos and stop-before-photo ordering without hardware."""
from hashlib import sha256
import json
from pathlib import Path
import queue
import signal
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest

from force_aware_act.control.camera_input import save_run_camera_photos
from force_aware_act.control.command_session import SessionOptions
from force_aware_act.control.goal_selection import select_goal
from force_aware_act.control.policy_input_recording import InputRecordingOptions


def pixels():
    image=np.zeros((480,640,3),dtype=np.uint8)
    image[0,0]=[11,22,33];image[-1,-1]=[44,55,66]
    return image


class Frame:
    def __init__(self,number,image=None):
        self.number=number;self.image=pixels() if image is None else image
    def get_frame_number(self):return self.number
    def get_data(self):return self.image
    def get_timestamp(self):return self.number*33.3
    def get_frame_timestamp_domain(self):return 'test_device_clock'


class Frames:
    def __init__(self,frame):self.frame=frame
    def get_color_frame(self):return self.frame


class Pipeline:
    def __init__(self,name,trace,*,next_number=11,fail=False):
        self.name,self.trace=name,trace
        self.pending=[Frames(Frame(10))]
        self.next_number,self.fail=next_number,fail
    def poll_for_frames(self):
        self.trace.append(('drain',self.name))
        return self.pending.pop() if self.pending else None
    def wait_for_frames(self,timeout_ms):
        self.trace.append(('wait',self.name))
        if self.fail:raise RuntimeError('camera unplugged')
        return Frames(Frame(self.next_number))


def test_queues_are_drained_and_lossless_files_match_policy_orientation(tmp_path):
    trace=[]
    pipes=[(name,Pipeline(name,trace)) for name in ('d455','d405')]
    report=save_run_camera_photos(tmp_path/'start',pipes,phase='start',reason='before_controller_startup')
    assert report['status']=='saved'
    first_wait=next(i for i,v in enumerate(trace) if v[0]=='wait')
    assert ('drain','d405') in trace[:first_wait]
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path/'start/d455_rgb.png')),pixels())
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path/'start/d405_rgb.png')),pixels()[::-1,::-1])
    meta=json.loads((tmp_path/'start/metadata.json').read_text())
    assert meta['images']['d405']['rotation_degrees']==180
    for entry in meta['images'].values():
        assert entry['frame_number']==11
        assert entry['received_monotonic_ns']>=meta['requested_monotonic_ns']
    assert meta['controller_state'] is None


def test_failed_camera_is_reported_without_using_queued_old_picture(tmp_path):
    trace=[]
    pipes=[('d455',Pipeline('d455',trace)),('d405',Pipeline('d405',trace,next_number=10))]
    report=save_run_camera_photos(tmp_path/'end',pipes,phase='end',reason='operator_interrupt',
                                 controller_state='SERVO_OFF_CONFIRMED')
    assert report['status']=='partial'
    assert set(report['metadata']['images'])=={'d455'}
    assert not (tmp_path/'end/d405_rgb.png').exists()
    assert 'previously queued' in report['metadata']['errors'][0]['message']
    assert report['metadata']['controller_state']=='SERVO_OFF_CONFIRMED'


def test_end_files_use_new_frames_and_keep_start_files(tmp_path):
    trace=[]
    start=[('d455',Pipeline('d455',trace,next_number=11))]
    end=[('d455',Pipeline('d455',trace,next_number=22))]
    save_run_camera_photos(tmp_path/'start',start,phase='start',reason='startup',camera_names=('d455',))
    before=(tmp_path/'start/d455_rgb.png').read_bytes()
    report=save_run_camera_photos(tmp_path/'end',end,phase='end',reason='run_duration_elapsed',camera_names=('d455',))
    assert report['metadata']['images']['d455']['frame_number']==22
    assert (tmp_path/'start/d455_rgb.png').read_bytes()==before
    with pytest.raises(FileExistsError):
        save_run_camera_photos(tmp_path/'start',start,phase='start',reason='startup',camera_names=('d455',))


def test_missing_or_unplugged_camera_has_explicit_partial_metadata(tmp_path):
    pipes=[('d455',Pipeline('d455',[],fail=True))]
    report=save_run_camera_photos(tmp_path/'end',pipes,phase='end',reason='camera_timeout')
    assert report['status']=='failed' and len(report['metadata']['errors'])==2
    assert (tmp_path/'end/metadata.json').exists()


@pytest.mark.parametrize('interrupt_at',['controller_start','start_photo'])
def test_real_entry_requests_stop_and_closes_owner_before_end_photos(tmp_path,monkeypatch,interrupt_at):
    from scripts.deployment import run_contact_controller as entry
    from force_aware_act.control import command_worker
    from force_aware_act.inference import real_robot, realtime_gc
    from force_aware_act.real_robot import checkpoint
    from force_aware_act.real_robot.config import RealRobotDataConfig
    import torch

    trace=[]
    class Camera:
        def start(self,config):return NS(get_device=lambda:NS(query_sensors=lambda:[]))
        def wait_for_frames(self,timeout_ms):return Frames(Frame(20))
        def poll_for_frames(self):return None
        def stop(self):trace.append('pipeline_stop')
    class Config:
        def enable_device(self,*a):pass
        def enable_stream(self,*a):pass
    rs=NS(pipeline=Camera,config=Config,stream=NS(color=1,depth=2),format=NS(rgb8=1,z16=2))
    monkeypatch.setitem(sys.modules,'pyrealsense2',rs)
    monkeypatch.setattr(torch,'set_num_threads',lambda _:None)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    data=RealRobotDataConfig()
    adapter=NS(model_kind='act',model=NS(config=NS(chunk_len=100)),data_config=data,
               normalization={'qpos_mean':[0.]*7},predict=lambda *a,**kw:None)
    monkeypatch.setattr(real_robot.RealRobotPolicyAdapter,'from_checkpoint',lambda *a,**kw:adapter)
    monkeypatch.setattr(checkpoint,'read_checkpoint',lambda _:None)
    monkeypatch.setattr(entry,'validate_checkpoint',lambda *a:'verified_fixture')
    class Guard:
        def start(self):return self
        def close(self):pass
        def snapshot(self):return {}
    monkeypatch.setattr(realtime_gc,'StaticGraphGCGuard',Guard)

    out=tmp_path/'run'
    class Monitor:
        def __init__(self,*a,**kw):
            trace.append('controller_start')
            self.origin_ns=time.monotonic_ns();self.run_id='fixture';self.closed=False
            self.feedback_out=queue.Queue()
            self.process=NS(is_alive=lambda:not self.closed)
            (out/'controller').mkdir()
            if interrupt_at=='controller_start':signal.raise_signal(signal.SIGINT)
        def stop(self,reason='parent_stop'):trace.append('stop:'+reason)
        def publish(self,*a,**kw):pytest.fail('no targets in this fixture')
        def close(self):
            trace.append('controller_closed')
            self.closed=True
            (out/'controller/report.json').write_text(json.dumps(dict(
                state='SERVO_OFF_CONFIRMED',outcome='ended',errors=[],
                first_safety_fault=None,calibration={},stop={'reason':'operator_interrupt'})))
    monkeypatch.setattr(command_worker,'CommandProcess',Monitor)

    def photo(directory,pipelines,**kw):
        phase=kw['phase'];trace.append('photo_'+phase)
        if phase=='end' and interrupt_at=='controller_start':
            assert 'controller_closed' in trace
        if phase=='start' and interrupt_at=='start_photo':signal.raise_signal(signal.SIGINT)
        return {'status':'saved','path':str(directory),'metadata':{}}
    monkeypatch.setattr(entry,'save_run_camera_photos',photo)
    sdk=tmp_path/'sdk.so';sdk.write_bytes(b'fixture')
    shim=tmp_path/'shim.so';shim.write_bytes(b'fixture_shim')
    digest=sha256(sdk.read_bytes()).hexdigest()
    shim.with_suffix('.json').write_text(json.dumps(dict(
        sdk_sha256=digest,sdk_path=str(sdk),shim_sha256=sha256(shim.read_bytes()).hexdigest())))
    args=NS(enable_control=True,operator_confirmed_no_contact=True,model_manifest_data=None,
        checkpoint=tmp_path/'weight.pt',sdk=sdk,transport=shim,output=out,
        input_recording_options=InputRecordingOptions(),deployment_snapshot=None,
        model_inference={'contact_latent_mode':'zero'},hud=False,hud_port=8787,
        seconds=3.,robot_ip='unused',prepare_only=True)
    options=SessionOptions(allow_hardware=True,expected_sdk_sha256=digest)
    result=entry._run_live_owned(args,select_goal('x13y07'),options,policy_kind='act')
    assert trace.index('photo_start')<trace.index('photo_end')<trace.index('pipeline_stop')
    if interrupt_at=='controller_start':
        assert trace.index('photo_start')<trace.index('controller_start')
        assert trace.index('stop:operator_interrupt')<trace.index('controller_closed')<trace.index('photo_end')
        assert result==0
    else:
        assert 'controller_start' not in trace and result==1
    report=json.loads((out/'report.json').read_text())
    assert report['camera_snapshots']['start']['status']=='saved'
    assert report['camera_snapshots']['end']['status']=='saved'
