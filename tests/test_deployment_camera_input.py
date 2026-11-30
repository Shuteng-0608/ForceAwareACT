"""Pixel-exact camera orientation and first-input provenance; no hardware."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from force_aware_act.control.camera_input import camera_input_contract, prepare_camera_rgb, save_input_snapshot


def marker_image():
    image=np.zeros((480,640,3),dtype=np.uint8)
    image[0,0]=[11,22,33];image[-1,-1]=[44,55,66]
    return image


def test_wrist_matches_collection_180_without_channel_change_or_interpolation():
    raw=marker_image();result=prepare_camera_rgb('d405',raw)
    np.testing.assert_array_equal(result[0,0],raw[-1,-1])
    np.testing.assert_array_equal(result[-1,-1],raw[0,0])
    np.testing.assert_array_equal(result,raw[::-1,::-1])
    assert result.flags.c_contiguous and result.flags.owndata
    assert not np.shares_memory(result,raw)
    np.testing.assert_array_equal(prepare_camera_rgb('d405',result),raw)


def test_head_is_unrotated_and_snapshot_owns_pixels():
    raw=marker_image();result=prepare_camera_rgb('d455',raw)
    np.testing.assert_array_equal(result,raw)
    raw[:]=255
    assert result[0,0].tolist()==[11,22,33]


@pytest.mark.parametrize('name,image',[('typo',marker_image()),('d405',np.zeros((480,640,3))),
    ('d455',np.zeros((640,480,3),dtype=np.uint8))])
def test_invalid_camera_or_stream_is_rejected(name,image):
    with pytest.raises(ValueError):prepare_camera_rgb(name,image)


def test_contract_is_detached_and_records_collection_rotation():
    first=camera_input_contract();first['rotation_degrees']['d405']=0
    assert camera_input_contract()['rotation_degrees']=={'d455':0,'d405':180}


def test_saved_snapshot_preserves_exact_policy_pixels_without_second_rotation(tmp_path):
    raw=marker_image();head=prepare_camera_rgb('d455',raw);wrist=prepare_camera_rgb('d405',raw)
    obs=SimpleNamespace(images=(head,wrist),image_timestamps_ns=(970_000_000,980_000_000),
        anchor_ns=1_000_000_000,state_timestamp_ns=999_000_000,qpos=np.arange(7,dtype=np.float32)/10)
    result=save_input_snapshot(tmp_path/'first',obs)
    assert result['status']=='saved'
    for name,expected in [('d455',head),('d405',wrist)]:
        np.testing.assert_array_equal(np.asarray(Image.open(tmp_path/'first'/f'{name}_rgb.png')),expected)
    metadata=json.loads((tmp_path/'first/metadata.json').read_text())
    assert metadata['images']['d405']['rgb_sha256']==hashlib.sha256(wrist.tobytes()).hexdigest()
    assert metadata['images']['d405']['age_ms']==20 and metadata['state_age_ms']==1
    np.testing.assert_array_equal(metadata['qpos_rad'],obs.qpos)


def test_invalid_snapshot_does_not_create_output(tmp_path):
    obs=SimpleNamespace(images=(marker_image(),),image_timestamps_ns=(1,))
    with pytest.raises(ValueError):save_input_snapshot(tmp_path/'bad',obs)
    assert not (tmp_path/'bad').exists()


def test_robot_cli_preview_exposes_rotation_without_hardware(capsys):
    from scripts.deployment.run_robot import main
    from force_aware_act.control.deployment_config import ROOT
    assert main(['--config',str(ROOT/'configs/deployment/sessions/collection_stiffness.json'),'--model','act'])==0
    preview=json.loads(capsys.readouterr().out)
    assert not preview['hardware_connected'] and not preview['commands_sent']
    assert preview['camera_input']['rotation_degrees']=={'d455':0,'d405':180}
