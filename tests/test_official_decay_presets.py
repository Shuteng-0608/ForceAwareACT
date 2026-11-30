"""Preset isolation and recording dispatch; all checks keep devices disabled."""
from copy import deepcopy
import json

import pytest

from force_aware_act.control.deployment_config import ROOT,load_deployment_config
from scripts.deployment import run_robot


FILES=[('k001',.01),('k01',.1),('k1',1.)]


def path(label):
    return ROOT/'configs/deployment/sessions'/f'best_start_official_{label}_45s.json'


def test_presets_only_change_official_decay_and_descriptive_output_identity():
    normalized=[]
    for label,value in FILES:
        raw=json.loads(path(label).read_text());resolved=load_deployment_config(path(label),'act')
        assert resolved.selection.config.aggregation=='official'
        assert resolved.selection.config.official_decay==value
        assert resolved.selection.config.query_hz==100
        assert resolved.seconds==resolved.max_seconds==45
        assert resolved.options.allow_hardware
        baseline=json.loads(resolved.selection.controller_baseline_json)
        assert baseline['velocity_ratio_percent']==baseline['acceleration_ratio_percent']==30
        assert json.loads(resolved.recording_json)==dict(enabled=False,hz=5,max_samples=256,near_hole_x_mm=420.)
        # Model-independent configuration checks use the locally available ACT
        # entry; remote acceptance separately pins act_best_start's exact hash.
        raw=deepcopy(raw);raw.pop('name');raw['run'].pop('reports_dir');raw['execution'].pop('official_decay')
        normalized.append(raw)
    assert normalized[0]==normalized[1]==normalized[2]


@pytest.mark.parametrize('label,value',FILES)
def test_preview_shows_recording_and_decay_without_starting_devices(label,value,monkeypatch,capsys):
    from scripts.deployment import run_contact_controller as shared
    monkeypatch.setattr(shared,'run_live',lambda *a,**k:pytest.fail('hardware from preview'))
    assert run_robot.main(['--config',str(path(label)),'--model','act','--seconds','45'])==0
    preview=json.loads(capsys.readouterr().out)
    assert not preview['hardware_connected'] and not preview['commands_sent']
    assert not preview['input_recording']['enabled'] and preview['input_recording']['hz']==5
    assert preview['goal_selection']['config']['official_decay']==value


def test_recording_dispatch_uses_selected_settings_without_hardware(monkeypatch,capsys):
    from scripts.deployment import run_contact_controller as shared
    calls=[]
    def journal(args,selected,options,**kwargs):
        assert not args.input_recording_options.enabled and args.seconds==45
        assert args.input_recording_options.hz==5
        calls.append(selected.config.official_decay)
        return 0
    monkeypatch.setattr(shared,'run_live',journal)
    for label,_ in FILES:
        assert run_robot.main(['--config',str(path(label)),'--model','act','--enable-control','--operator-confirmed-no-contact'])==0
    assert calls==[.01,.1,1.]
