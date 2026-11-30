import copy
import math
import pytest
import torch

from force_aware_act.real_robot.lr_schedule import (
    VERSION, apply_schedule, factor, schedule_state, validate_config, validate_saved_schedule,
)

CONFIG = dict(version=VERSION, total_steps=100000, warmup_steps=2500,
              initial_factor=.1, minimum_factor=.1)
SETTINGS = dict(learning_rate=1e-5, backbone_learning_rate=1e-5)


def test_exact_endpoints_and_continuity():
    assert factor(CONFIG, 1) == .1
    assert factor(CONFIG, 2500) == 1
    assert factor(CONFIG, 100000) == .1
    assert factor(CONFIG, 2501) < 1
    assert factor(CONFIG, 2501) > .999999
    assert all(factor(CONFIG, s) <= factor(CONFIG, s + 1) for s in range(1, 2500))
    assert all(factor(CONFIG, s) >= factor(CONFIG, s + 1) for s in range(2500, 100000))


@pytest.mark.parametrize('change', [dict(warmup_steps=1), dict(total_steps=2500),
                                   dict(initial_factor=0), dict(minimum_factor=float('nan'))])
def test_invalid_configuration(change):
    with pytest.raises(ValueError):
        validate_config(dict(CONFIG, **change))


@pytest.mark.parametrize('step', [0, -1, 100001, 1.5])
def test_invalid_step(step):
    with pytest.raises(ValueError):
        factor(CONFIG, step)


def test_resume_uses_same_next_lr_and_optimizer_updates():
    def create():
        p = [torch.nn.Parameter(torch.tensor([.3])), torch.nn.Parameter(torch.tensor([-.2]))]
        return p, torch.optim.AdamW([dict(params=[p[0]], name='main', lr=1e-5),
                                    dict(params=[p[1]], name='backbone', lr=1e-5)])
    p, optim = create()
    for step in range(1, 2501):
        apply_schedule(optim, CONFIG, step, SETTINGS)
        optim.zero_grad(); sum(x.square().sum() for x in p).backward(); optim.step()
    payload = dict(run_config={'learning_rate_schedule': CONFIG}, global_step=2500,
                   training_config=SETTINGS, optimizer_state=copy.deepcopy(optim.state_dict()),
                   lr_schedule_state=schedule_state(CONFIG, 2500, SETTINGS))
    validate_saved_schedule(payload, CONFIG)
    pp, resumed = create()
    for a, b in zip(pp, p):
        a.data.copy_(b.data)
    resumed.load_state_dict(payload['optimizer_state'])
    for optimizer, params in [(optim, p), (resumed, pp)]:
        apply_schedule(optimizer, CONFIG, 2501, SETTINGS)
        optimizer.zero_grad(); sum(x.square().sum() for x in params).backward(); optimizer.step()
    assert all(torch.equal(a, b) for a, b in zip(p, pp))
    for bad in ['state', 'optimizer', 'identity']:
        changed = copy.deepcopy(payload)
        if bad == 'state': changed['lr_schedule_state']['completed_steps'] += 1
        if bad == 'optimizer': changed['optimizer_state']['param_groups'][0]['lr'] *= 2
        expected = dict(CONFIG, minimum_factor=.2) if bad == 'identity' else CONFIG
        with pytest.raises(ValueError): validate_saved_schedule(changed, expected)


def test_old_constant_checkpoints_remain_supported():
    validate_saved_schedule({'run_config': {}}, None)


def test_minimum_epoch_stopping_counts_after_protection():
    from force_aware_act.real_robot.training_control import EarlyStoppingConfig, EarlyStoppingController
    stop = EarlyStoppingController(EarlyStoppingConfig(12000, 50, .001))
    for epoch in range(100, 17001, 100):
        stop.update(1., completed_epochs=epoch, step=epoch * 5)
        assert stop.stopped == (epoch == 17000)


def test_prefix_diagnostics_respect_padding(monkeypatch):
    from types import SimpleNamespace
    from force_aware_act.real_robot import training
    from force_aware_act.real_robot.wrench_metrics import evaluate_sensor_force
    model = torch.nn.Identity(); model.config = SimpleNamespace()
    prediction = torch.arange(1, 101).view(1, 100, 1).repeat(2, 1, 7).float()
    padding = torch.zeros(2, 100, dtype=torch.bool); padding[1, 50:] = True
    target = torch.zeros_like(prediction); target[padding] = float('nan')
    batch = SimpleNamespace(batch_size=2, action_chunk=target, action_padding_mask=padding,
                            qpos=torch.zeros(2, 7))
    batch.to = lambda device: batch
    monkeypatch.setattr(training, 'deployment_predictions', lambda *a, **k: {'pred_action': prediction})
    norm = SimpleNamespace(force_std=[1.] * 6, qpos_mean=[0.] * 7, qpos_std=[1.] * 7,
                           action_mean=[0.] * 7, action_std=[1.] * 7)
    result = evaluate_sensor_force('act', model, [batch], norm, 'cpu',
                                    force_representation='end_effector_wrench6', detailed=True)
    assert result['action_prefix10_mae_rad'] == 5.5
    assert result['action_prefix50_mae_rad'] == 25.5
    assert result['action_prefix100_mae_rad'] == result['action_mae_rad']
