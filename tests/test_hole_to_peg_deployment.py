"""Task-isolated model registration and measured completion targets, no devices."""
import json
from pathlib import Path

import numpy as np
import pytest

from force_aware_act.control.contracts import Feedback, Goal, Pose
from force_aware_act.control.deployment_config import DEFAULT_REGISTRY, ROOT, load_deployment_config
from force_aware_act.control.execution import ActionLimiter
from force_aware_act.control.supervision import GoalMonitor, SafetySupervisor
from scripts.deployment import run_contact_controller, run_robot

TASK='hole_to_peg_25points50'
CONFIG=ROOT/'configs/deployment/sessions/hole_to_peg_25points.json'
LEGACY=ROOT/'configs/deployment/sessions/collection_stiffness.json'
GOALS=ROOT/'configs/deployment/goals'/TASK
IDS=[f'x{x:02d}y{y:02d}' for x in range(12,17) for y in range(6,11)]
REGISTRY=json.loads(DEFAULT_REGISTRY.read_text())['models']
MODELS=sorted(n for n in REGISTRY if '_hole_to_peg_' in n)
CASES=[(n,c) for n in MODELS for c in (['action'] if n.startswith('act_') else ['action','force','moment'])]


def test_new_task_has_ten_models_26_weights_and_25_exclusive_goal_paths():
    assert len(MODELS)==10 and len(CASES)==26
    new=json.loads(CONFIG.read_text());old=json.loads(LEGACY.read_text())
    assert new['task_id']==TASK
    assert set(new['goals'])-{'_comments'}==set(IDS)
    assert not new['session']['allow_hardware']
    for goal_id in IDS:
        path=(CONFIG.parent/new['goals'][goal_id]).resolve()
        assert path==GOALS/f'{goal_id}.json'
        if goal_id in old['goals']:
            assert path!=(LEGACY.parent/old['goals'][goal_id]).resolve()


@pytest.mark.parametrize('name,choice',CASES)
@pytest.mark.parametrize('hz',[50,100])
def test_each_weight_uses_own_contract_and_all_new_task_targets(name,choice,hz):
    original=CONFIG.read_bytes()
    reference=load_deployment_config(CONFIG,name,checkpoint_selection=choice,query_hz=hz)
    manifest=json.loads(reference.model_manifest_json)
    assert reference.snapshot()['task_id']==TASK and manifest['deployment_task_id']==TASK
    assert manifest['checkpoint_selection']==choice
    assert reference.checkpoint.name=={'action':'best.pt','force':'best_force.pt','moment':'best_moment.pt'}[choice]
    assert 'hole_to_peg_25points50_no_deadband_20261104' in str(reference.checkpoint)
    assert manifest['data_contract']['config'].get('force_deadband_thresholds') is None
    assert reference.selection.config.action_chunk_len==100 and reference.selection.config.max_prediction_age_ms==1000.
    assert reference.selection.config.query_hz==hz and reference.selection.config.execute_hz==100
    for goal_id in IDS:
        selected=load_deployment_config(CONFIG,name,goal_id=goal_id,checkpoint_selection=choice,query_hz=hz)
        assert Path(selected.snapshot()['goal_path'])==GOALS/f'{goal_id}.json'
        assert selected.selection.config.goal.goal_id==goal_id
        assert selected.checkpoint==reference.checkpoint and selected.options==reference.options
    assert CONFIG.read_bytes()==original


@pytest.mark.parametrize('name,choice',CASES)
def test_weight_preview_never_initializes_devices(name,choice,capsys,monkeypatch):
    monkeypatch.setattr(run_contact_controller,'run_live',lambda *a,**kw:pytest.fail('device dispatch'))
    assert run_robot.main(['--config',str(CONFIG),'--model',name,'--goal-id','x16y10',
                          '--checkpoint-selection',choice,'--query-hz','100','--seconds','3'])==0
    preview=json.loads(capsys.readouterr().out)
    assert not preview['hardware_connected'] and not preview['commands_sent'] and not preview['hud']['started']
    assert preview['model_manifest']['checkpoint_selection']==choice
    assert preview['deployment_configuration']['task_id']==TASK


@pytest.mark.parametrize('config,model',[(LEGACY,'act_hole_to_peg_d455_chunk100_nodb'),(CONFIG,'act')])
def test_cross_task_same_goal_id_rejected_before_live_dispatch(config,model,monkeypatch):
    monkeypatch.setattr(run_contact_controller,'run_live',lambda *a,**kw:pytest.fail('cross-task device dispatch'))
    with pytest.raises(ValueError,match='task mismatch'):
        load_deployment_config(config,model,goal_id='x14y08')
    with pytest.raises(SystemExit):
        run_robot.main(['--config',str(config),'--model',model,'--goal-id','x14y08','--enable-control'])


def test_unknown_peg_and_absent_act_force_weights_are_rejected():
    name='act_hole_to_peg_d455_chunk100_nodb'
    with pytest.raises(ValueError,match='unknown goal-id'):
        load_deployment_config(CONFIG,name,goal_id='x17y08')
    with pytest.raises(ValueError,match='not registered'):
        load_deployment_config(CONFIG,name,checkpoint_selection='force')


@pytest.mark.parametrize('goal_id',IDS)
def test_goal_monitor_reaches_only_selected_peg_sphere_after_dwell(goal_id):
    goal=Goal(**json.loads((GOALS/f'{goal_id}.json').read_text()))
    other_id=next(x for x in IDS if x!=goal_id)
    other=Goal(**json.loads((GOALS/f'{other_id}.json').read_text()))
    assert goal.radius_m==.004 and goal.dwell_ms==500. and not goal.verified
    assert goal.pose_source=='m6_ccs40_right_flange_fk'
    assert np.linalg.norm(np.array(goal.target_position_m)-other.target_position_m)>.008
    monitor=GoalMonitor(goal);wrong=GoalMonitor(other)
    for i in range(51):
        t=1_000_000_000+i*10_000_000
        feedback=Feedback(t,i+1,(0.,)*7,(0.,)*7,(0.,)*7,t,True,'offline-goal-test')
        pose=Pose(t,goal.frame_id,goal.target_position_m,(0.,0.,0.,1.))
        status=monitor.update(feedback,t,pose);wrong_status=wrong.update(feedback,t,pose)
        if i<50:assert status['status']!='COARSE_REACHED'
    assert status['status']=='COARSE_REACHED' and wrong_status['status']=='RUNNING'


def test_collection_joint_limits_match_bridge_backup_guard():
    # bridge_both_test.yaml: soft limits off, extension .02, tolerance .0001.
    # Right arm is indices 7..13 in joint_model.hpp, ordered Joint1_R..Joint7_R.
    base_lower = np.array([-3.1067, -1.6760, 0., -2.5307, -3.1067, -1.0472, -1.5708])
    base_upper = np.array([1.5708, 0., 3.1067, .1000, 3.1067, 1.0472, 1.5708])
    selected = load_deployment_config(CONFIG, 'act_htp_dual_chunk100_fair_seed2')
    limits = selected.selection.config.limits
    np.testing.assert_array_equal(limits.joint_min_rad, np.round(base_lower - .0201, 8))
    np.testing.assert_array_equal(limits.joint_max_rad, np.round(base_upper + .0201, 8))


@pytest.mark.parametrize('joint', range(7))
@pytest.mark.parametrize('upper', [False, True])
@pytest.mark.parametrize('outside', [False, True])
def test_collection_joint_limits_reject_only_outside_bounds(joint, upper, outside):
    selected = load_deployment_config(CONFIG, 'act_htp_dual_chunk100_fair_seed2')
    limits = selected.selection.config.limits
    q = (np.array(limits.joint_min_rad) + limits.joint_max_rad) / 2
    edge = limits.joint_max_rad[joint] if upper else limits.joint_min_rad[joint]
    q[joint] = edge + ((1 if upper else -1) * 1e-6 if outside else 0.)
    now = 1_000_000_000
    feedback = Feedback(now, 1, tuple(q), (0.,)*7, (0.,)*7, now, True,
                        'offline-collection-limits', raw_external_nm=(0.,)*7, internal_nm=(0.,)*7)
    result = ActionLimiter(limits).apply(q, feedback, now)
    supervisor = SafetySupervisor(selected.selection.config)
    supervisor.ingest(feedback, now)
    if outside:
        assert result['fault'] == 'target_joint_limit' and result['action_rad'] is None
        assert supervisor.first_fault['reason'] == 'measured_joint_limit'
    else:
        assert result['fault'] is None and result['action_rad'] == q.tolist()
        assert supervisor.first_fault is None
