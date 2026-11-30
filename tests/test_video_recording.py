"""Verify the opt-in deployment flag and real MP4 recording without devices."""

import json
import os
import signal

import numpy as np
import pytest

from force_aware_act.control.deployment_config import ROOT
from force_aware_act.control.video_recording import FRAME_SHAPE, VIDEO_FPS, VideoRecorder
from scripts.deployment import run_robot


@pytest.mark.parametrize('enabled', [False, True])
def test_video_switch_preview_does_not_start_devices_or_create_output(enabled, tmp_path, capsys):
    args = ['--config', str(ROOT / 'configs/deployment/sessions/wipe_whiteboard.json'),
            '--model', 'act_wwb_dual_chunk100_seed0', '--output', str(tmp_path / 'run')]
    if enabled:
        args.append('--record-video')
    assert run_robot.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    video = result['video_recording']
    assert video['enabled'] is enabled and not video['started']
    assert video['files'] == ['video/d455.mp4', 'video/d405.mp4']
    assert result['hardware_connected'] is False and result['commands_sent'] is False
    assert not (tmp_path / 'run').exists()


def test_video_encoder_drops_only_its_own_frames_and_finalizes_after_sigint(tmp_path):
    cv2 = pytest.importorskip('cv2')
    recorder = VideoRecorder(tmp_path / 'video', ('d455', 'd405'))
    red = np.full(FRAME_SHAPE, [230, 20, 10], dtype=np.uint8)
    blue = np.full(FRAME_SHAPE, [10, 20, 230], dtype=np.uint8)
    # Hold one slot to emulate encoder backpressure without relying on timing.
    slot = recorder._slots[0]
    assert slot.acquire(False)
    try:
        recorder.start()
        os.kill(recorder._worker.pid, signal.SIGINT)
        recorder.capture('d455', red, received_ns=1_000_000_000, frame_number=10)
        recorder.capture('d405', blue, received_ns=1_000_000_010, frame_number=11)
    finally:
        slot.release()
        try:
            # This D405 sample is before its next 15 Hz slot.
            recorder.capture('d405', blue, received_ns=1_033_000_010, frame_number=12)
            recorder.capture('d455', red, received_ns=1_067_000_000, frame_number=13)
        finally:
            report = recorder.close()

    assert report['status'] == 'saved'
    assert report['frames_dropped'] == {'d455': 1, 'd405': 0}
    assert report['frames_written'] == {'d455': 1, 'd405': 1}
    assert recorder.close() == report
    rows = [json.loads(line) for line in (tmp_path / 'video/frames.jsonl').read_text().splitlines()]
    assert [(x['camera'], x['video_frame_index'], x['frame_number'], x['received_monotonic_ns']) for x in rows] == [
        ('d405', 0, 11, 1_000_000_010), ('d455', 0, 13, 1_067_000_000)]
    for name, dominant in [('d455', 2), ('d405', 0)]:
        video = cv2.VideoCapture(str(tmp_path / 'video' / f'{name}.mp4'))
        try:
            assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(VIDEO_FPS)
            ok, decoded = video.read()
            assert ok and decoded.shape == FRAME_SHAPE
            assert np.argmax(decoded[240, 320]) == dominant
            assert not video.read()[0]
        finally:
            video.release()
