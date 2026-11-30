"""Fair seed2..5 weights select their identity without changing robot settings."""
import json
from pathlib import Path

import pytest

from force_aware_act.control.deployment_config import ROOT, load_deployment_config
from scripts.deployment import run_contact_controller, run_robot


CONFIG = ROOT / 'configs/deployment/sessions/hole_to_peg_25points.json'
CASES = [
    ('act', 'act_htp_dual_chunk100_fair_seed2', 103500,
     'e78e4a9722e0732bedef68502f21e33713dcadd1328cd26b17de5be24afa5173'),
    ('contact', 'contact_htp_dual_h20x10_f20x10_chunk100_fair_seed2', 62000,
     'cc12aa042ee02e8e69ed122134488b64dca1e3c05e4e63b13164145425554758'),
    ('act', 'act_htp_dual_chunk100_fair_seed3', 58500,
     '1fddc13f1be65781531fd56675d2105c9608771f6cdc37379935e31c02a36ecb'),
    ('contact', 'contact_htp_dual_h20x10_f20x10_chunk100_fair_seed3', 54500,
     '748e8d83bb9519ebaab13a93caed12b3fdebde8de99a9f28b11017411730992b'),
    ('act', 'act_htp_dual_chunk100_fair_seed4', 79000,
     'a7c9fe446f3decc4ae1c4aece02dbbb0b86a3109c757ada683c976e0b92a6361'),
    ('contact', 'contact_htp_dual_h20x10_f20x10_chunk100_fair_seed4', 61000,
     'ac1a5c04a8dea0526d32a265f4493aff0907368d406cd2e4c79676050bef6c0f'),
    ('act', 'act_htp_dual_chunk100_fair_seed5', 56500,
     'a03aa5d5114a23845812bb8fa7b70819fd69f79850c5170073f671cddfdfa51d'),
    ('contact', 'contact_htp_dual_h20x10_f20x10_chunk100_fair_seed5', 65500,
     'a8503cb788e34b1e3531d1191b5fd92469fb8f28ae79387894f566e2374140c9'),
]


@pytest.mark.parametrize('kind,name,step,digest', CASES)
@pytest.mark.parametrize('hz', [50, 100])
def test_fair_seed_identity_contract_and_shared_robot_parameters(kind, name, step, digest, hz):
    before = CONFIG.read_bytes()
    selected = load_deployment_config(CONFIG, name, goal_id='x15y07', query_hz=hz)
    reference = load_deployment_config(CONFIG, name.rsplit('_seed', 1)[0] + '_seed1',
                                       goal_id='x15y07', query_hz=hz)
    manifest = json.loads(selected.model_manifest_json)
    assert selected.policy_kind == kind
    seed = int(name.rsplit('_seed', 1)[1])
    assert manifest['training_seed'] == seed
    assert manifest['checkpoint_global_step'] == step
    assert manifest['checkpoint_sha256'] == digest
    assert manifest['deployment_task_id'] == 'hole_to_peg_25points50'
    assert selected.checkpoint == (Path(
        '/home/shutiao/ForceAwareACT_workspace/model_library/hole_peg_dual_fair_20261109_v1/runs'
    ) / f'{kind}_seed{seed}/best.pt')
    assert selected.checkpoint_selection == 'action'
    assert selected.snapshot()['available_checkpoint_selections'] == ['action']
    assert selected.selection.config.camera_names == ('d455', 'd405')
    assert selected.selection.config.action_chunk_len == 100
    assert selected.selection.config.max_prediction_age_ms == 1000.
    assert selected.selection.config.query_hz == hz
    assert selected.selection.config.execute_hz == 100
    assert selected.selection.config.goal == reference.selection.config.goal
    assert selected.selection.config.limits == reference.selection.config.limits
    assert selected.selection.controller_baseline_json == reference.selection.controller_baseline_json
    assert selected.options == reference.options
    assert manifest['model_config'] == json.loads(reference.model_manifest_json)['model_config']
    assert manifest['data_contract'] == json.loads(reference.model_manifest_json)['data_contract']
    assert json.loads(selected.inference_json) == {'contact_latent_mode': 'zero', 'deterministic_prior': True}
    assert CONFIG.read_bytes() == before


@pytest.mark.parametrize('kind,name,step,digest', CASES)
@pytest.mark.parametrize('hz', [50, 100])
def test_fair_seed_entry_preview_has_no_device_dispatch(kind, name, step, digest, hz, capsys, monkeypatch):
    monkeypatch.setattr(run_contact_controller, 'run_live',
                        lambda *a, **kw: pytest.fail('preview must not dispatch hardware'))
    assert run_robot.main(['--config', str(CONFIG), '--model', name, '--goal-id', 'x16y10',
                           '--query-hz', str(hz), '--seconds', '3']) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not preview['hardware_connected'] and not preview['commands_sent']
    assert not preview['hud']['started']
    assert preview['model_kind'] == kind and preview['checkpoint_sha256'] == digest


@pytest.mark.parametrize('kind,name,step,digest', CASES)
@pytest.mark.parametrize('choice', ['force', 'moment'])
def test_fair_seed_unregistered_checkpoint_never_falls_back(kind, name, step, digest, choice):
    with pytest.raises(ValueError, match='not registered'):
        load_deployment_config(CONFIG, name, checkpoint_selection=choice)
