"""Five-point ACT models retain the shared execution and correct completion goal."""
import json

import pytest

from force_aware_act.control.deployment_config import DEFAULT_REGISTRY, ROOT, load_deployment_config
from force_aware_act.real_robot.config import RealRobotDataConfig
from scripts.deployment import run_contact_controller, run_robot


CONFIG = ROOT/'configs/deployment/sessions/collection_stiffness.json'
GOALS = ('x12y06','x12y08','x13y09','x14y08','x16y08')
VARIANTS = (
    ('dual',1,('d455','d405'),'6a771e7eb5a7668044998032cbb5856532dae20e904a8ba55c1e9174df8e97e7',12250),
    ('d455',2,('d455',),'bda6200c7090349bb22ace07d6361dc91b2bdeb4b4bef1a00efcb0762f1b9a67',7750),
)


@pytest.mark.parametrize('camera,number,cameras,digest,step', VARIANTS)
@pytest.mark.parametrize('goal',GOALS)
@pytest.mark.parametrize('hz',[50,100])
def test_registered_model_camera_contract_goal_and_preview(camera,number,cameras,digest,step,goal,hz,monkeypatch,capsys):
    before=CONFIG.read_bytes()
    name=f'act_5points_{camera}_chunk100'
    selected=load_deployment_config(CONFIG,name,goal_id=goal,query_hz=hz)
    manifest=json.loads(selected.model_manifest_json)
    cfg=RealRobotDataConfig.from_dict(manifest['data_contract']['config'])
    assert selected.policy_kind=='act' and manifest['model_kind']=='act'
    assert manifest['checkpoint_sha256']==digest and manifest['checkpoint_global_step']==step
    assert manifest['model_library_id']==number and set(manifest['trained_goal_ids'])==set(GOALS)
    assert selected.checkpoint.name=='best.pt'
    assert selected.checkpoint.parent.name==f'{number:02d}_act_{camera}_ah100'
    assert '5points_x12_59_v3_20261030_act_ah100' in str(selected.checkpoint)
    assert cfg.camera_names==cameras and cfg.action_rate_hz==100
    assert manifest['force_input']=='none'
    assert manifest['policy_inputs']==[*(f'RGB {c}' for c in cameras),'qpos_rad']
    assert selected.selection.config.camera_names==cameras
    assert selected.selection.config.query_hz==hz and selected.selection.config.execute_hz==100
    assert selected.selection.config.action_chunk_len==100 and selected.selection.config.max_prediction_age_ms==1000
    assert selected.selection.config.goal.goal_id==goal
    assert selected.selection.config.goal.radius_m==.004 and selected.selection.config.goal.dwell_ms==500
    assert selected.selection.config.goal.pose_source=='m6_ccs40_right_flange_fk'
    assert selected.options.ft_force_hard_n==(20.,20.,60.)
    assert selected.options.servo_off_on_fault and selected.options.servo_off_after_standstill
    reference=load_deployment_config(CONFIG,'act_d455_chunk100',goal_id=goal,query_hz=hz)
    assert selected.selection.controller_baseline_json==reference.selection.controller_baseline_json
    assert selected.selection.config.limits==reference.selection.config.limits
    assert selected.options==reference.options
    monkeypatch.setattr(run_contact_controller,'run_live',lambda *a,**kw:pytest.fail('hardware accessed'))
    assert run_robot.main(['--config',str(CONFIG),'--model',name,'--goal-id',goal,
                           '--query-hz',str(hz),'--seconds','3'])==0
    preview=json.loads(capsys.readouterr().out)
    assert not preview['hardware_connected'] and not preview['commands_sent'] and not preview['hud']['started']
    assert preview['camera_input']['camera_names']==list(cameras)
    assert preview['policy_inputs']==manifest['policy_inputs']
    assert preview['checkpoint_sha256']==digest
    assert preview['goal_selection']['config']['goal']['goal_id']==goal
    assert CONFIG.read_bytes()==before


def test_new_dataset_does_not_replace_the_previous_model_aliases_or_x14_target():
    entries=json.loads(DEFAULT_REGISTRY.read_text())['models']
    for name in ('act_chunk100','act_d455_chunk100','contact_d455_h4x50_f4x50_chunk100'):
        assert '5points' not in entries[name]['checkpoint']
    goal=load_deployment_config(CONFIG,'act_5points_dual_chunk100',goal_id='x14y08').selection.config.goal
    previous=json.loads((ROOT/'configs/deployment/goals/sensor55/x14y08.json').read_text())
    assert list(goal.target_position_m)==previous['target_position_m']


@pytest.mark.parametrize('camera,number,cameras,digest,step',VARIANTS)
def test_selected_model_and_goal_reach_live_boundary_without_hardware(camera,number,cameras,digest,step,tmp_path,monkeypatch):
    config=json.loads(CONFIG.read_text())
    for section,keys in [('robot',['sdk','transport']),('session',['ft_calibration_file','ft_compensation_library']),
                         ('hud',['config']),('run',['reports_dir'])]:
        for key in keys:config[section][key]=str((CONFIG.parent/config[section][key]).resolve())
    config['goals']={k:v if k=='_comments' else str((CONFIG.parent/v).resolve()) for k,v in config['goals'].items()}
    config['session']['allow_hardware']=True
    path=tmp_path/'session.json';path.write_text(json.dumps(config));before=path.read_bytes();calls=[]
    def capture(args,selected,options,*,policy_kind):
        assert policy_kind=='act' and options.allow_hardware
        assert args.checkpoint.parent.name==f'{number:02d}_act_{camera}_ah100'
        assert args.model_manifest_data['checkpoint_sha256']==digest
        assert selected.config.camera_names==cameras and selected.config.goal.goal_id=='x12y06'
        assert selected.config.query_hz==100 and selected.config.aggregation=='official'
        assert selected.config.official_decay==.05
        assert 'act_5points_' in args.output.name
        calls.append(args.checkpoint)
        return 0
    monkeypatch.setattr(run_contact_controller,'run_live',capture)
    assert run_robot.main(['--config',str(path),'--model',f'act_5points_{camera}_chunk100',
                           '--goal-id','x12y06','--query-hz','100','--aggregation','official',
                           '--official-decay','0.05','--seconds','3','--enable-control',
                           '--operator-confirmed-no-contact'])==0
    assert len(calls)==1 and path.read_bytes()==before
