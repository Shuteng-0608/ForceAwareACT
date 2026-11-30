"""Symmetric physical deadbands, causal packing, checkpoint identity and gradients."""

from dataclasses import asdict, replace
import copy
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from force_aware_act.real_robot.force_preprocessing import apply_force_deadband
from force_aware_act.real_robot.config import RealRobotDataConfig, WRENCH_UNITS
from force_aware_act.real_robot.sampling import pack_torque_history, pack_future_torque
from force_aware_act.real_robot.reader import discover_real_robot_episodes
from force_aware_act.real_robot.normalization import compute_real_robot_normalization_stats
from force_aware_act.real_robot.data import RealRobotHighRateDataset
from force_aware_act.real_robot.training import make_model_config, build_model, build_criterion, forward_training, RealRobotOptimizationConfig
from force_aware_act.real_robot.checkpoint import save_checkpoint, read_checkpoint, restore_checkpoint
from force_aware_act.inference.real_robot import RealRobotObservation, RealRobotPolicyAdapter, validate_data_contract
from force_aware_act.act_aligned_training.high_rate_data import collate_high_rate_samples


THRESHOLDS = (.06, .05, .05, .002, .003, .0009)


def helper(filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location("deadband_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dimension", [3, 6, 7])
def test_symmetric_inclusive_boundaries_and_no_shrinkage(dimension):
    thresholds = np.linspace(.01, .1, dimension)
    outside = np.nextafter(thresholds, np.inf)
    values = np.stack([-outside, -thresholds, -.5*thresholds, np.zeros(dimension),
                       .5*thresholds, thresholds, outside])
    original = values.copy()
    result = apply_force_deadband(values, thresholds)
    np.testing.assert_array_equal(result[1:6], 0)
    np.testing.assert_array_equal(result[[0,6]], values[[0,6]])
    np.testing.assert_array_equal(values, original)
    np.testing.assert_array_equal(result, -apply_force_deadband(-values, thresholds))
    np.testing.assert_array_equal(apply_force_deadband(values, None), values)
    np.testing.assert_array_equal(apply_force_deadband(values, np.zeros(dimension)), values)


@pytest.mark.parametrize("values", [(1,2), (-1,)*6, (float("nan"),)*6,
                                   (float("inf"),)*6, (True,)*6, ("0.1",)*6, 1.])
def test_invalid_threshold_configuration_is_rejected(values):
    with pytest.raises(ValueError, match="deadband"):
        replace(helper("test_real_robot_wrench6.py").config(), force_deadband_thresholds=values)


def test_config_roundtrip_disabled_identity_and_contract_mismatch():
    cfg = helper("test_real_robot_wrench6.py").config()
    assert "force_deadband_thresholds" not in cfg.to_dict()
    assert "force_preprocessing" not in cfg.contract_dict()
    new = replace(cfg, force_deadband_thresholds=THRESHOLDS)
    assert RealRobotDataConfig.from_dict(json.loads(json.dumps(new.to_dict()))) == new
    validate_data_contract(new.contract_dict(), new)
    with pytest.raises(ValueError, match="config"):
        validate_data_contract(cfg.contract_dict(), new)
    with pytest.raises(ValueError):
        apply_force_deadband(np.ones((3,6)), [float("nan")]*6)


@pytest.mark.parametrize("interval_ms", [10, 50])
def test_packing_preserves_missing_masks_times_and_causal_history(interval_ms):
    cfg = replace(helper("test_real_robot_wrench6.py").config(),
                  history_interval_ms=interval_ms, history_max_samples_per_interval=20,
                  future_force_interval_ms=interval_ms, future_force_max_samples_per_interval=20)
    filtered = replace(cfg, force_deadband_thresholds=THRESHOLDS)
    times = np.rint(np.arange(-60, 61)*1e9/300).astype(np.int64)
    times = np.delete(times, [12,38,70])
    values = np.repeat(np.array([-.5,.5,-2,2])[:,None],6,axis=1)
    values = np.resize(values,(len(times),6))*np.array(THRESHOLDS)
    for fn in (lambda c:pack_torque_history(times,values,0,c),
               lambda c:pack_future_torque(times,values,0,200//interval_ms,c,strict_horizon=True)):
        old,new=fn(cfg),fn(filtered)
        for field in ("relative_times","sample_padding_mask","interval_padding_mask","sample_counts"):
            np.testing.assert_array_equal(getattr(old,field),getattr(new,field))
        assert not new.sample_padding_mask.all()
        assert np.any(np.all(new.values==0,axis=-1)&~new.sample_padding_mask)
        valid = ~new.sample_padding_mask
        outside = np.abs(old.values[valid]) > np.array(THRESHOLDS)
        np.testing.assert_array_equal(new.values[valid][outside],old.values[valid][outside])
    before=pack_torque_history(times,values,0,filtered)
    values[times>0]=1e9
    after=pack_torque_history(times,values,0,filtered)
    np.testing.assert_array_equal(before.values,after.values)


def fixture_data(root, history_ms=10, future_ms=10):
    fixtures=helper("test_real_robot_wrench6.py")
    path=fixtures.episode(root)
    cfg=replace(fixtures.config(),force_deadband_thresholds=THRESHOLDS,
                history_interval_ms=history_ms,history_max_samples_per_interval=20,
                future_force_interval_ms=future_ms,future_force_max_samples_per_interval=20)
    with h5py.File(path,"r+") as f:
        ds=f["observations/ee_wrench"]
        pattern=np.array([-.5,.5,-1,1,2,-3])
        # Explicit repeated rows mix positive, negative and surviving readings.
        values=pattern[np.arange(len(ds))%6,None]*np.array(THRESHOLDS)
        ds[:]=values
    records=discover_real_robot_episodes(root,cfg)
    norm=compute_real_robot_normalization_stats(root,records,cfg)
    mc=make_model_config("contact",cfg,compact=True,chunk_len=100,pretrained=False,
                         force_prediction_steps=200//future_ms,strict_force_horizon=True)
    dataset=RealRobotHighRateDataset(root,records,norm,mc,cfg)
    return path,cfg,norm,mc,dataset,values


def test_normalization_and_offline_online_history_and_endpoint_agree(tmp_path):
    path,cfg,norm,mc,ds,values=fixture_data(tmp_path)
    expected=values.copy()
    expected[np.abs(expected)<=np.array(THRESHOLDS)]=0
    np.testing.assert_allclose(norm.force_mean,expected.mean(0),atol=1e-12)
    np.testing.assert_allclose(norm.force_std,np.maximum(expected.std(0),cfg.force_std_floor),atol=1e-12)
    assert any(abs(x)>0 for x in norm.force_mean)  # physical zero != normalized zero
    sample=ds[10]
    endpoint=cfg.samples_per_future_force_interval-1
    torch.testing.assert_close(sample.future_force_target,sample.future_force_intervals[:,endpoint])
    torch.testing.assert_close(sample.future_force_target_padding_mask,sample.future_force_sample_padding_mask[:,endpoint])
    model=build_model("contact",asdict(mc),initialize_pretrained=False)
    adapter=RealRobotPolicyAdapter(model,model_kind="contact",normalization=norm.to_dict(),
        data_config=cfg,data_contract=cfg.contract_dict())
    episode=ds.raw_episodes[0];anchor=int(episode.anchor_timestamps_ns[ds.index[10][1]])
    state,_=episode.observation_indices(anchor)
    snapshot=RealRobotObservation(anchor,tuple(episode.images_at(anchor)),(anchor,)*2,
        episode.qpos[state],anchor,episode.torque_timestamps_ns,episode.force)
    inputs=adapter.prepare_snapshot(snapshot)
    torch.testing.assert_close(inputs.online_force_intervals[0],sample.online_force_intervals,rtol=0,atol=0)
    torch.testing.assert_close(inputs.online_force_sample_padding_mask[0],sample.online_force_sample_padding_mask)
    changed=episode.force.copy();changed[episode.torque_timestamps_ns>anchor]=1e10
    next_inputs=adapter.prepare_snapshot(replace(snapshot,torque_values=changed))
    torch.testing.assert_close(next_inputs.online_force_intervals,inputs.online_force_intervals,rtol=0,atol=0)
    with h5py.File(path,"r") as f:np.testing.assert_array_equal(f["observations/ee_wrench"][:],values)
    # Held-out data never changes the training normalization.
    fixtures=helper("test_real_robot_wrench6.py");fixtures.episode(tmp_path,"validation",offset=1e9)
    records=[r for r in discover_real_robot_episodes(tmp_path,cfg) if r.episode_id=="train"]
    assert compute_real_robot_normalization_stats(tmp_path,records,cfg)==norm


@pytest.mark.parametrize("kind,history,future", [("contact",10,10),("motion",50,10),("contact",50,50)])
def test_contact_and_motion_backward_with_deadband_targets(tmp_path,kind,history,future):
    _,cfg,norm,mc,ds,_=fixture_data(tmp_path,history,future)
    mc=make_model_config(kind,cfg,compact=True,chunk_len=100,pretrained=False,
                         force_prediction_steps=200//future,strict_force_horizon=True)
    model=build_model(kind,asdict(mc),initialize_pretrained=False)
    batch=collate_high_rate_samples([ds[10],ds[11]])
    outputs,loss=forward_training(kind,model,build_criterion(kind,RealRobotOptimizationConfig()),batch,
                                 sample_posterior=False)
    assert outputs["pred_action"].shape==(2,100,7)
    assert outputs["pred_force"].shape==(2,200//future,6)
    assert torch.isfinite(loss["loss_total"])
    loss["loss_total"].backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_checkpoint_persists_deadband_and_rejects_changed_resume_before_mutation(tmp_path):
    fixture=helper("test_real_robot_training.py")
    metadata=fixture._metadata()
    cfg=replace(RealRobotDataConfig(),force_deadband_thresholds=(.1,)*7)
    metadata.update(data_config=cfg.to_dict(),data_contract=cfg.contract_dict())
    model=torch.nn.Linear(7,7);optimizer=torch.optim.AdamW(model.parameters());sampler=torch.Generator().manual_seed(7)
    checkpoint=tmp_path/"last.pt"
    save_checkpoint(checkpoint,model=model,optimizer=optimizer,sampler=sampler,global_step=2,metadata=metadata)
    payload=read_checkpoint(checkpoint)
    assert restore_checkpoint(payload,model=model,optimizer=optimizer,sampler=sampler,expected=metadata)==2
    original=model.weight.detach().clone()
    changed=copy.deepcopy(metadata);changed["data_config"]["force_deadband_thresholds"]=(.2,)*7
    with pytest.raises(ValueError,match="data_config"):
        restore_checkpoint(payload,model=model,optimizer=optimizer,sampler=sampler,expected=changed)
    torch.testing.assert_close(model.weight,original)


def test_analysis_statistics_and_cli():
    path=Path(__file__).parents[1]/"scripts/analyze_wrench_background.py"
    spec=importlib.util.spec_from_file_location("background_analysis",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    values=np.array([[-.01,-.02,-.03,-.001,-.002,-.0003],[.01,.02,.03,.001,.002,.0003]])
    np.testing.assert_array_equal(module.distribution(values)["mean"],np.zeros(6))
    np.testing.assert_allclose(module.distribution(values)["abs_p99"],abs(values[0]))
    np.testing.assert_allclose(module.fit_thresholds(values),abs(values[0]))
    with pytest.raises(ValueError):module.fit_thresholds(np.empty((0,6)))
    runner=helper("test_real_robot_training.py")._runner()
    args=runner.parser().parse_args(["--data-root","data","--output-dir","out",
                                   "--force-deadband-thresholds",*map(str,THRESHOLDS)])
    assert args.force_deadband_thresholds==list(THRESHOLDS)
