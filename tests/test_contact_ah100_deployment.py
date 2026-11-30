"""Contact-zero camera/history/future variants, tested without hardware."""
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from force_aware_act.control.deployment_config import ROOT, load_deployment_config
from force_aware_act.control.deployment_model import adapter_contract, force_prediction_record
from force_aware_act.inference.real_robot import RealRobotPolicyAdapter, RealRobotObservationBuffer
from force_aware_act.real_robot.config import RealRobotDataConfig, WRENCH_UNITS
from force_aware_act.real_robot.sampling import pack_torque_history, pack_future_torque
from force_aware_act.real_robot.training import make_model_config, build_model
from scripts.deployment import run_robot, run_contact_controller


CONFIG = ROOT/'configs/deployment/sessions/collection_stiffness.json'
VARIANTS = [(2,'dual',20,10,20,10),(3,'dual',4,50,20,10),
            (4,'d455',20,10,20,10),(5,'d455',4,50,20,10),
            (6,'dual',4,50,4,50),(7,'d455',4,50,4,50)]


def alias(camera,h,hm,f,fm):
    return f'contact_{camera}_h{h}x{hm}_f{f}x{fm}_chunk100'


@pytest.mark.parametrize('number,camera,h,hm,f,fm',VARIANTS)
@pytest.mark.parametrize('hz',[50,100])
def test_registered_model_resolves_exact_contract_and_disabled_preview(number,camera,h,hm,f,fm,hz,capsys,monkeypatch):
    name = alias(camera,h,hm,f,fm)
    reference = load_deployment_config(CONFIG,'act_d455_chunk100',query_hz=hz)
    model = load_deployment_config(CONFIG,name,query_hz=hz)
    manifest = json.loads(model.model_manifest_json)
    data = RealRobotDataConfig.from_dict(manifest['data_contract']['config'])
    assert data.history_intervals==h and data.history_period_ns==hm*1_000_000
    assert data.future_force_period_ns==fm*1_000_000
    assert manifest['force_output']['endpoint_steps']==f
    assert manifest['model_library_id']==number
    assert model.selection.config.action_chunk_len==100
    assert model.selection.config.max_prediction_age_ms==1000.
    assert model.selection.config.query_hz==hz and model.selection.config.execute_hz==100
    assert model.selection.config.goal==reference.selection.config.goal
    assert model.selection.config.limits==reference.selection.config.limits
    assert model.selection.controller_baseline_json==reference.selection.controller_baseline_json
    assert model.options==reference.options
    assert json.loads(model.inference_json)==dict(contact_latent_mode='zero',deterministic_prior=True)
    assert model.snapshot()['overrides']=={'query_hz':hz}
    expected=load_deployment_config(CONFIG,'act_d455_chunk100').snapshot()['configuration']
    assert model.snapshot()['configuration']==expected
    monkeypatch.setattr(run_contact_controller,'run_live',lambda *a,**kw:pytest.fail('hardware dispatch'))
    assert run_robot.main(['--config',str(CONFIG),'--model',name,'--query-hz',str(hz),
                           '--goal-id','x14y08','--seconds','3'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['model_kind']=='contact' and not result['commands_sent']
    assert not result['hardware_connected'] and not result['hud']['started']
    assert result['goal_selection']['config']['query_hz']==hz
    assert result['camera_input']['camera_names']==(['d455','d405'] if camera=='dual' else ['d455'])
    assert result['policy_inputs'][-1]=='sensor_wrench_history'


def test_explicit_rate_override_preserves_common_file_and_rejects_unsupported_rate(tmp_path):
    raw=CONFIG.read_bytes();data=json.loads(raw)
    # Preserve all absolute input references when relocating an editable file.
    for section,keys in [('robot',['sdk','transport']),('session',['ft_calibration_file','ft_compensation_library']),
                         ('hud',['config']),('run',['reports_dir'])]:
        for key in keys:data[section][key]=str((CONFIG.parent/data[section][key]).resolve())
    data['goals']={k:(v if k=='_comments' else str((CONFIG.parent/v).resolve())) for k,v in data['goals'].items()}
    data['execution']['query_hz']=100
    p=tmp_path/'shared.json';p.write_text(json.dumps(data));before=p.read_bytes()
    name=alias('d455',4,50,4,50)
    assert load_deployment_config(p,name).selection.config.query_hz==100
    assert load_deployment_config(p,name,query_hz=50).selection.config.query_hz==50
    assert p.read_bytes()==before and CONFIG.read_bytes()==raw
    for hz in [True,75,0]:
        with pytest.raises(ValueError,match='query_hz'):load_deployment_config(p,name,query_hz=hz)


def configuration(camera,hm,fm):
    return RealRobotDataConfig(camera_names=('d455','d405') if camera=='dual' else ('d455',),
        image_height=32,image_width=32,force_representation='end_effector_wrench6',
        wrench_component_units=WRENCH_UNITS,wrench_frame='right_ft_measurement',
        force_std_floor=(.01,.01,.01,.001,.001,.001),
        history_interval_ms=50 if hm==50 else None,
        history_max_samples_per_interval=20 if hm==50 else None,
        future_force_interval_ms=50 if fm==50 else None,
        future_force_max_samples_per_interval=20 if fm==50 else None)


@pytest.mark.parametrize('number,camera,h,hm,f,fm',VARIANTS)
def test_causal_sensor_history_nominal_force_slots_and_decoder_alignment(number,camera,h,hm,f,fm):
    torch.manual_seed(10)
    data=configuration(camera,hm,fm)
    mc=make_model_config('contact',data,compact=True,chunk_len=100,pretrained=False,
                         force_prediction_steps=f,strict_force_horizon=True)
    model=build_model('contact',asdict(mc),initialize_pretrained=False)
    stats={f'{key}_{suffix}':[v]*size for key,size in [('qpos',7),('action',7),('force',6)]
           for suffix,v in [('mean',1.),('std',2.)]}
    adapter=RealRobotPolicyAdapter(model,model_kind='contact',normalization=stats,
                                   data_config=data,data_contract=data.contract_dict())
    buffer=RealRobotObservationBuffer(data)
    anchor=1_000_000_000
    times=anchor-200_000_000+np.rint(np.arange(1,61)*1e9/300).astype(np.int64)
    # A missing native sample must stay masked, without shifting adjacent data.
    times=np.delete(times,7)
    for t in times:
        buffer.append_sensor_wrench(int(t),np.arange(6,dtype=np.float32)+3,frame_id=data.wrench_frame)
    buffer.append_state(anchor,np.full(7,3.))
    for name in data.camera_names:buffer.append_image(name,anchor,np.zeros((32,32,3),np.uint8))
    inputs=adapter.prepare_observation(buffer,anchor)
    assert inputs.images.shape==(1,len(data.camera_names),3,32,32)
    capacity=20 if hm==50 else 8
    assert inputs.online_force_intervals.shape==(1,h,capacity,6)
    assert int((~inputs.online_force_sample_padding_mask).sum())==59
    mask=inputs.online_force_sample_padding_mask
    torch.testing.assert_close(inputs.online_force_intervals[~mask],
                               torch.tensor((np.arange(6)+2)/2,dtype=torch.float32).expand(59,6))
    assert (inputs.online_force_intervals[mask]==0).all()
    captured=[]
    hooks=[head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
           for head in [model.force_head,model.high_rate_force_head]]
    out=adapter.predict_prepared(inputs,contact_latent_mode='zero')
    for handle in hooks:handle.remove()
    assert out['pred_action'].shape==(100,7)
    assert out['pred_force'].shape==(f,6)
    slots=3 if fm==10 else 15
    assert out['pred_force_highrate'].shape==(f,slots,6)
    assert out['pred_force_highrate_timestamps_ns'].shape==(f,slots)
    assert out['pred_force_highrate_timestamps_ns'][-1,-1]==anchor+200_000_000
    if fm==50:
        np.testing.assert_array_equal(out['pred_force_timestamps_ns']-anchor,[50_000_000,100_000_000,150_000_000,200_000_000])
    # Both heads use the same decoder starts [0..19] or [0,5,10,15].
    hooks=[];hidden=[]
    hooks.append(model.query_decoder.register_forward_hook(lambda module,args,output:hidden.append(output)))
    adapter.predict_prepared(inputs)
    for handle in hooks:handle.remove()
    expected=hidden[0][:,:f*(fm//10):fm//10]
    for value in captured:torch.testing.assert_close(value,expected,rtol=0,atol=0)
    buffer.append_sensor_wrench(anchor+1,np.full(6,999.),frame_id=data.wrench_frame)
    future=adapter.predict(buffer,anchor)
    for key in ['pred_action','pred_force','pred_force_highrate']:
        np.testing.assert_array_equal(out[key],future[key])
    contract=adapter_contract(adapter)
    assert contract['data_contract']['config']['camera_names']==list(data.camera_names)
    record=force_prediction_record(out)
    assert 'pred_action' not in record and len(record['pred_force_highrate'])==f
    assert json.loads(json.dumps(record))==record


def test_history50_boundary_overflow_and_future50_missing_slots():
    cfg=configuration('d455',50,50)
    times=np.rint(np.arange(0,61)*1e9/300).astype(np.int64)
    values=np.repeat(np.arange(61)[:,None],6,axis=1)
    history=pack_torque_history(times,values,200_000_000,cfg)
    assert history.values.shape==(4,20,6) and history.sample_counts.tolist()==[15]*4
    assert history.values[0,0,0]==1 and history.values[-1,14,0]==60
    assert history.sample_padding_mask[:,15:].all()
    with pytest.raises(ValueError,match='capacity exceeded'):
        pack_torque_history(np.arange(21)+1,np.zeros((21,6)),50_000_000,cfg)
    future=pack_future_torque(times,values,0,4,cfg,strict_horizon=True)
    fine=pack_future_torque(times,values,0,20,configuration('d455',10,10),strict_horizon=True)
    np.testing.assert_array_equal(future.values[:,:15].reshape(60,6),fine.values[:,:3].reshape(60,6))
    assert future.sample_padding_mask[:,15:].all()


def test_legacy_serialization_and_act_forecast_logging_remain_compatible():
    original=RealRobotDataConfig()
    assert 'history_interval_ms' not in original.to_dict()
    assert 'future_force_interval_ms' not in original.to_dict()
    assert RealRobotDataConfig.from_dict(original.to_dict())==original
    assert force_prediction_record({'pred_action':np.zeros((100,7))})=={}
    with pytest.raises(ValueError,match='frame'):
        RealRobotObservationBuffer(configuration('d455',50,50)).append_sensor_wrench(
            1,np.zeros(6),frame_id='wrong')
