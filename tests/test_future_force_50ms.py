"""Independent 50 ms future labels, decoder times, and contact posterior alignment."""

from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from force_aware_act.real_robot.config import RealRobotDataConfig
from force_aware_act.real_robot.sampling import pack_future_torque, future_torque_slot_indices
from force_aware_act.real_robot.reader import discover_real_robot_episodes
from force_aware_act.real_robot.normalization import compute_real_robot_normalization_stats
from force_aware_act.real_robot.data import RealRobotHighRateDataset
from force_aware_act.real_robot.training import (
    make_model_config, build_model, build_criterion, forward_training, deployment_predictions,
    RealRobotOptimizationConfig, evaluate,
)
from force_aware_act.models.act_aligned.config import ACTAlignedHighRateConfig, canonical_model_config
from force_aware_act.models.act_aligned.contact_latent import ACTAlignedHighRateContactPosterior
from force_aware_act.act_aligned_training.high_rate_data import collate_high_rate_samples
from force_aware_act.inference.real_robot import RealRobotPolicyAdapter, RealRobotObservation
from force_aware_act.high_rate_force import build_future_force_intervals


def helper(name):
    spec = importlib.util.spec_from_file_location("future50_" + name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def coarse(config):
    return replace(config, history_interval_ms=50, history_max_samples_per_interval=20,
                   future_force_interval_ms=50, future_force_max_samples_per_interval=20)


def test_config_duration_and_legacy_serialization():
    old = RealRobotDataConfig()
    assert "future_force_interval_ms" not in old.to_dict()
    cfg = coarse(old)
    assert cfg.future_force_period_ns == 50_000_000
    assert cfg.samples_per_future_force_interval == 15 and cfg.future_force_sample_capacity == 20
    assert RealRobotDataConfig.from_dict(cfg.to_dict()) == cfg
    model = make_model_config("contact", cfg, compact=True, chunk_len=100,
                             force_prediction_steps=4, strict_force_horizon=True, pretrained=False)
    assert model.force_action_stride == 5 and model.force_action_steps == 20
    assert model.future_force_interval_s * model.force_prediction_len == .2
    default = make_model_config("contact", old, compact=True, pretrained=False)
    legacy = asdict(default); legacy.pop("future_force_interval_duration_s")
    assert canonical_model_config(legacy) == canonical_model_config(asdict(default))
    with pytest.raises(ValueError, match="whole action"):
        replace(cfg, future_force_interval_ms=15)
    with pytest.raises(ValueError, match="capacity"):
        replace(cfg, future_force_max_samples_per_interval=14)
    with pytest.raises(ValueError, match="fit within"):
        replace(model, force_prediction_steps=21)


def test_future50_preserves_all_sixty_fine_slots_and_holes():
    old = RealRobotDataConfig(); cfg = coarse(old)
    times = np.rint(np.arange(1, 80) * 1e9 / 300).astype(np.int64)
    times = np.delete(times, [7, 29])
    force = np.repeat(np.arange(len(times))[:, None], 7, axis=1).astype(np.float32)
    fine = pack_future_torque(times, force, 0, 20, old, strict_horizon=True)
    new = pack_future_torque(times, force, 0, 4, cfg, strict_horizon=True)
    assert new.values.shape == (4, 20, 7)
    np.testing.assert_array_equal(fine.values[:, :3].reshape(-1, 7), new.values[:, :15].reshape(-1, 7))
    np.testing.assert_array_equal(fine.sample_padding_mask[:, :3].ravel(), new.sample_padding_mask[:, :15].ravel())
    indices, targets = future_torque_slot_indices(times, 0, 4, cfg, strict_horizon=True)
    np.testing.assert_array_equal(targets[:, -1], [50_000_000,100_000_000,150_000_000,200_000_000])
    assert (times[indices[indices >= 0]] <= 200_000_000).all()
    late = times.copy(); late[late == 200_000_000] = 201_000_000
    clipped = pack_future_torque(late, force, 0, 4, cfg, strict_horizon=True)
    assert clipped.sample_padding_mask[-1,14]
    assert clipped.sample_padding_mask[:,15:].all()


@pytest.mark.parametrize("cameras", [("d455",), ("d455","d405")])
def test_future50_data_heads_gradients_and_causal_prediction(tmp_path, cameras):
    fixtures = helper("test_real_robot_wrench6"); fixtures.episode(tmp_path)
    cfg = coarse(replace(fixtures.config(), camera_names=cameras))
    records = discover_real_robot_episodes(tmp_path,cfg)
    norm = compute_real_robot_normalization_stats(tmp_path,records,cfg)
    mc = make_model_config("contact",cfg,compact=True,chunk_len=100,
        force_prediction_steps=4,strict_force_horizon=True,pretrained=False)
    ds = RealRobotHighRateDataset(tmp_path,records,norm,mc,cfg)
    batch = collate_high_rate_samples([ds[2],ds[3]])
    batch.validate(mc)
    assert batch.future_force_intervals.shape == (2,4,20,6)
    torch.testing.assert_close(batch.future_force_target,batch.future_force_intervals[:,:,14],rtol=0,atol=0)
    assert torch.equal(batch.force_target_padding_mask,batch.future_force_sample_padding_mask[:,:,14])
    model = build_model("contact",asdict(mc),initialize_pretrained=False)
    captured=[]
    handles=[head.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
             for head in (model.force_head,model.high_rate_force_head)]
    out,loss=forward_training("contact",model,build_criterion("contact",RealRobotOptimizationConfig()),batch,
                              sample_posterior=False)
    for handle in handles:handle.remove()
    assert out['pred_action'].shape == (2,100,7)
    assert out['pred_force'].shape == (2,4,6) and out['pred_force_highrate'].shape == (2,4,20,6)
    for tensor in captured:torch.testing.assert_close(tensor,out['decoder_hidden'][:,[0,5,10,15]],rtol=0,atol=0)
    loss['loss_total'].backward()
    assert model.high_rate_force_encoder.input_projection.weight.grad.abs().sum()>0
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    model.eval()
    with torch.no_grad():
        first=deployment_predictions('contact',model,batch)
        other=deployment_predictions('contact',model,replace(batch,
            action_chunk=torch.full_like(batch.action_chunk,float('nan')),
            future_force_intervals=torch.full_like(batch.future_force_intervals,float('nan'))))
    torch.testing.assert_close(first['pred_force'],other['pred_force'],rtol=0,atol=0)
    metrics=evaluate('contact',model,[batch],norm,'cpu',force_representation='end_effector_wrench6')
    assert metrics['force_evaluation_steps']==4 and metrics['force_evaluation_duration_s']==.2
    payload=dict(format_version='real_robot_training_v1',model_kind='contact',model_config=asdict(mc),
        model_state=model.state_dict(),data_config=cfg.to_dict(),data_contract=cfg.contract_dict(),normalization=norm.to_dict())
    adapter=RealRobotPolicyAdapter.from_checkpoint(payload)
    raw=ds.raw_episodes[0];anchor=int(raw.valid_anchor_ns[-1]);state,_=raw.observation_indices(anchor)
    observation=RealRobotObservation(anchor_ns=anchor,images=tuple(raw.images_at(anchor)),
        image_timestamps_ns=(anchor,)*len(cameras),qpos=raw.qpos[state],state_timestamp_ns=anchor,
        torque_timestamps_ns=raw.torque_timestamps_ns,torque_values=raw.force)
    prediction=adapter.predict_prepared(adapter.prepare_snapshot(observation))
    assert prediction['pred_force_highrate'].shape==(4,15,6)
    assert prediction['pred_force_highrate_timestamps_ns'][-1,-1]==anchor+200_000_000
    np.testing.assert_array_equal(prediction['pred_force_timestamps_ns']-anchor,
        [50_000_000,100_000_000,150_000_000,200_000_000])
    assert ds.sample_trace(2)['future_force']['prediction_duration_s']==.2


def test_posterior_force_tokens_cover_five_corresponding_action_steps():
    cfg=make_model_config('contact',coarse(RealRobotDataConfig()),compact=True,
        chunk_len=100,force_prediction_steps=4,pretrained=False)
    posterior=ACTAlignedHighRateContactPosterior(cfg)
    q=torch.zeros(1,7);action=torch.randn(1,100,7);force=torch.randn(1,4,cfg.d_model)
    action_mask=torch.zeros(1,100,dtype=torch.bool);action_mask[:,0]=True
    force_mask=torch.tensor([[False,False,True,False]])
    inputs=[];handle=posterior.contact_step_norm.register_forward_pre_hook(lambda m,args:inputs.append(args[0]))
    mu,_,_=posterior(q,action,force,action_padding_mask=action_mask,
                     future_force_interval_padding_mask=force_mask,sample=False);handle.remove()
    expected=force.masked_fill(force_mask.unsqueeze(-1),0).repeat_interleave(5,dim=1)
    expected=expected.masked_fill(action_mask[:,:20].unsqueeze(-1),0)
    expected=torch.cat([expected,torch.zeros(1,80,cfg.d_model)],dim=1)
    base=posterior.action_adapter(action.masked_fill(action_mask.unsqueeze(-1),0))
    torch.testing.assert_close(inputs[0],base+expected,rtol=0,atol=0)
    assert mu.shape==(1,32)


def test_simulation_future_boundaries_can_span_five_action_steps():
    states=np.arange(21)*.01;times=np.arange(1,61)/300;values=np.ones((60,6))
    packed=build_future_force_intervals(times,values,states,state_index=0,chunk_len=4,
                                      max_samples_per_interval=20,action_stride=5)
    assert packed.values.shape==(4,20,6) and packed.valid_sample_count==60


def test_future50_cli_records_duration_and_restores_checkpoint(tmp_path,capsys):
    helpers=helper('test_real_robot_cli');root,old_path=helpers._data(tmp_path)
    data=RealRobotDataConfig.from_dict(json.loads(old_path.read_text()));cfg=coarse(data)
    config=tmp_path/'future50.json';config.write_text(json.dumps(cfg.to_dict()))
    out=tmp_path/'run';args=helpers._args(root,config,out,1)+['--chunk-len','100','--force-prediction-steps','4',
        '--strict-force-horizon','--validation-anchor-stride','10','--selection-metric','episode_macro_action_mae_rad']
    runner=helpers._runner();result=runner.main(args)
    assert result['checkpoint_round_trip']=='passed'
    manifest=json.loads((out/'run_manifest.json').read_text());h=manifest['prediction_horizons']
    assert h['force_prediction_duration_s']==.2 and h['future_force_interval_s']==.05
    assert h['force_nominal_samples']==60 and h['force_decoder_action_indices']==[0,5,10,15]
    resumed=helpers._args(root,config,out,2)+args[len(helpers._args(root,config,out,1)):]+['--resume',str(out/'last.pt')]
    assert runner.main(resumed)['checkpoint_round_trip']=='passed'
    changed=tmp_path/'fine.json';changed.write_text(json.dumps(replace(cfg,future_force_interval_ms=10).to_dict()))
    with pytest.raises(ValueError,match='model_config|data_config'):
        runner.main(helpers._args(root,changed,out,3)+['--chunk-len','100','--force-prediction-steps','4',
            '--resume',str(out/'last.pt')])
    capsys.readouterr()
