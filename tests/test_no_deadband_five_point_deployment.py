"""Eight pinned five-point policies use their own contract and shared robot settings."""
import json

import pytest

from force_aware_act.control.deployment_config import DEFAULT_REGISTRY,ROOT,load_deployment_config
from force_aware_act.real_robot.config import RealRobotDataConfig
from scripts.deployment import run_contact_controller,run_robot


CONFIG=ROOT/'configs/deployment/sessions/collection_stiffness.json'
ARCHIVE='/home/shutiao/ForceAwareACT_workspace/model_library/5points_x12_59_v3_20261104_no_deadband'
CASES=(
    (1,'contact','dual',20,10,'8da1652c0cc6b8c62a52f61de8640b208919d42d16364ff42d0ebc3b51a278a1'),
    (2,'contact','dual',4,50,'277deecf20aef8b48525032ed9788146d758091837ccefc2eef0db7a84a82572'),
    (3,'contact','d455',20,10,'0680f5bec9bfd5f6085c5781fc671c090cccec6c1347a9b79f13aa785d4e973c'),
    (4,'contact','d455',4,50,'46f0484f7ee9268bf78821808f420f2e8b928333204eb6c75202b9fa9303d4a0'),
    (5,'motion','dual',20,10,'8d201826db10c228ce3944b459200878880510f7a05ccdfc6b6f1f3e7000c7a6'),
    (6,'motion','dual',4,50,'a6247edc37a582f0ebe82211117876942dc77fe1e4b2a2cecfbc3604fc15e54e'),
    (7,'motion','d455',20,10,'5e37119e88b11d7d89b54b9e4b966663beb4c14938d2f5cf139134975ff79096'),
    (8,'motion','d455',4,50,'2400b9a45d9359a312facb589375b0e82432b729b3f8fd0d94a3505de7d8bbcc'),
)


def alias(kind,camera,count,ms):
    return f'{kind}_5points_{camera}_h{count}x{ms}_f{count}x{ms}_chunk100_nodb'


@pytest.mark.parametrize('number,kind,camera,count,ms,digest',CASES)
@pytest.mark.parametrize('hz',[50,100])
def test_registered_contract_and_disabled_preview(number,kind,camera,count,ms,digest,hz,monkeypatch,capsys):
    before=CONFIG.read_bytes();name=alias(kind,camera,count,ms)
    selected=load_deployment_config(CONFIG,name,query_hz=hz,goal_id='x14y08')
    reference=load_deployment_config(CONFIG,'act_5points_d455_chunk100',query_hz=hz,goal_id='x14y08')
    m=json.loads(selected.model_manifest_json);cfg=RealRobotDataConfig.from_dict(m['data_contract']['config'])
    assert selected.policy_kind==kind and m['model_kind']==kind
    assert str(selected.checkpoint).startswith(ARCHIVE+'/models/') and selected.checkpoint.name=='best.pt'
    assert m['model_library_id']==number and m['checkpoint_sha256']==digest
    assert m['checkpoint_selection']=='action'
    assert selected.selection.config.camera_names==cfg.camera_names==(('d455','d405') if camera=='dual' else ('d455',))
    assert cfg.force_dim==6 and cfg.force_representation=='end_effector_wrench6'
    assert getattr(cfg,'force_deadband_thresholds',None) is None and 'force_preprocessing' not in m['data_contract']
    assert cfg.history_intervals==count and cfg.history_period_ns==ms*1_000_000
    assert cfg.future_force_period_ns==ms*1_000_000
    assert m['force_output']['endpoint_steps']==count and m['force_output']['nominal_samples_per_interval']==ms//10*3
    assert selected.selection.config.query_hz==hz and selected.selection.config.execute_hz==100
    assert selected.selection.config.action_chunk_len==100 and selected.selection.config.max_prediction_age_ms==1000
    assert selected.options==reference.options and selected.selection.config.limits==reference.selection.config.limits
    assert selected.selection.controller_baseline_json==reference.selection.controller_baseline_json
    assert selected.selection.config.goal==reference.selection.config.goal
    assert json.loads(selected.inference_json)==dict(contact_latent_mode='zero',deterministic_prior=True)
    monkeypatch.setattr(run_contact_controller,'run_live',lambda *a,**kw:pytest.fail('device access'))
    assert run_robot.main(['--config',str(CONFIG),'--model',name,'--goal-id','x14y08',
                           '--query-hz',str(hz),'--seconds','3'])==0
    p=json.loads(capsys.readouterr().out)
    assert p['model_kind']==kind and p['checkpoint_sha256']==digest
    assert not p['commands_sent'] and not p['hardware_connected'] and not p['hud']['started']
    assert p['policy_inputs']==[*(f'RGB {n}' for n in cfg.camera_names),'qpos_rad','sensor_wrench_history']
    assert CONFIG.read_bytes()==before


@pytest.mark.parametrize('number,kind,camera,count,ms,digest',CASES)
def test_enabled_route_passes_actual_motion_or_contact_kind_to_live_boundary(number,kind,camera,count,ms,digest,tmp_path,monkeypatch):
    data=json.loads(CONFIG.read_text())
    for section,keys in [('robot',['sdk','transport']),('session',['ft_calibration_file','ft_compensation_library']),
                         ('hud',['config']),('run',['reports_dir'])]:
        for key in keys:data[section][key]=str((CONFIG.parent/data[section][key]).resolve())
    data['goals']={k:v if k=='_comments' else str((CONFIG.parent/v).resolve()) for k,v in data['goals'].items()}
    data['session']['allow_hardware']=True;p=tmp_path/'session.json';p.write_text(json.dumps(data));calls=[]
    def capture(args,selection,options,*,policy_kind):
        assert policy_kind==kind and args.model_manifest_data['model_kind']==kind
        assert args.model_manifest_data['checkpoint_sha256']==digest
        assert str(args.checkpoint).startswith(ARCHIVE)
        assert selection.config.goal.goal_id=='x12y06' and selection.config.query_hz==100
        assert selection.config.execute_hz==100 and selection.config.aggregation=='official'
        assert options.ft_force_hard_n==(20.,20.,60.)
        calls.append(policy_kind);return 0
    monkeypatch.setattr(run_contact_controller,'run_live',capture)
    assert run_robot.main(['--config',str(p),'--model',alias(kind,camera,count,ms),'--goal-id','x12y06',
                           '--query-hz','100','--aggregation','official','--official-decay','0.05',
                           '--enable-control','--operator-confirmed-no-contact','--seconds','3'])==0
    assert calls==[kind]


def test_new_batch_keeps_existing_models_and_unseen_goal_distinct():
    registry=json.loads(DEFAULT_REGISTRY.read_text())['models']
    for n in ('act_5points_d455_chunk100','act_5points_dual_chunk100','contact_d455_h4x50_f4x50_chunk100'):
        assert '20261104_no_deadband' not in registry[n]['checkpoint']
    name=alias('motion','d455',4,50)
    chosen=load_deployment_config(CONFIG,name,goal_id='x14y09',query_hz=100)
    assert chosen.selection.config.goal.goal_id=='x14y09'
    assert 'x14y09' not in json.loads(chosen.model_manifest_json)['trained_goal_ids']
