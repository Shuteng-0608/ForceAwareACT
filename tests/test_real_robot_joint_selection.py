"""Unit and replay tests for two-stage joint-constrained contact selection."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from force_aware_act.real_robot.joint_selection import (
    JointSelectionConfig,
    JointSelectionController,
    gated_metric_names,
    resolve_joint_selection_config,
)


def make_eval(action=0.010, free=None, contact=None):
    row = {"episode_macro_action_mae_rad": action}
    if free is not None:
        row["episode_macro_action_free_mae_rad"] = free
    if contact is not None:
        row["episode_macro_action_contact_mae_rad"] = contact
    return row


def make_obj(force=0.35, moment=0.015):
    return {"action": 0.010, "force": force, "moment": moment}


def test_config_validation_and_metric_mapping():
    cfg = JointSelectionConfig()
    assert cfg.min_step == 20000
    assert cfg.max_force_rel_degradation == pytest.approx(0.20)
    assert cfg.max_moment_rel_degradation == pytest.approx(0.20)
    assert JointSelectionConfig.from_dict(cfg.to_dict()) == cfg
    assert gated_metric_names("contact", "end_effector_wrench6") == ("force", "moment")
    assert gated_metric_names("motion", "end_effector_force3") == ("force",)
    assert gated_metric_names("contact", "flange_force3") == ("force",)
    assert gated_metric_names("contact", "joint_torque7") == ("torque",)
    with pytest.raises(ValueError, match="not act"):
        gated_metric_names("act", "end_effector_wrench6")
    with pytest.raises(ValueError, match="equal 1.0"):
        JointSelectionConfig(action_free_weight=0.6, action_contact_weight=0.6)
    with pytest.raises(ValueError, match="min_step"):
        JointSelectionConfig(min_step=0)
    with pytest.raises(ValueError, match="top_k"):
        JointSelectionConfig(top_k=0)


def test_stage1_gate_blocks_late_degraded_action_minimum():
    cfg = JointSelectionConfig(min_step=20000, max_force_rel_degradation=0.20, max_moment_rel_degradation=0.20,
                               top_k=3, min_candidate_step_gap=3000)
    c = JointSelectionController(cfg, ("force", "moment"))
    # Early force/moment optimum before min_step establishes running minima.
    r1 = c.update(make_eval(0.012, 0.010, 0.014), make_obj(0.320, 0.0140), completed_epochs=2600, step=13000)
    assert not r1["gate_passed"] and r1["saved_slot"] is None and c.best is None
    # Step 20k locks phase reference (free=0.010, contact=0.012 => score=1.0).
    r2 = c.update(make_eval(0.011, 0.010, 0.012), make_obj(0.340, 0.0145), completed_epochs=4000, step=20000)
    assert r2["gate_passed"] and r2["score"] == pytest.approx(1.0) and r2["saved_slot"] == 0
    assert c.score_mode == "phase_normalized"
    # Step 49k: strong action improvement, +13.7% force / +14.8% moment -> passes gate!
    r3 = c.update(make_eval(0.00914, 0.0085, 0.0096), make_obj(0.364, 0.0160), completed_epochs=9800, step=49000)
    assert r3["gate_passed"] and r3["saved_slot"] == 1 and c.best["step"] == 49000
    # Step 125k: slightly lower action MAE, but +31% force / +32% moment -> rejected by Stage-1 gate!
    r4 = c.update(make_eval(0.00887, 0.0080, 0.0092), make_obj(0.420, 0.0185), completed_epochs=25000, step=125000)
    assert not r4["gate_passed"] and r4["saved_slot"] is None
    assert c.best["step"] == 49000


def test_phase_balanced_score_rewards_contact_precision_over_dominant_free_phase():
    cfg = JointSelectionConfig(min_step=10, action_free_weight=0.5, action_contact_weight=0.5,
                               top_k=3, min_candidate_step_gap=10)
    c = JointSelectionController(cfg, ("force", "moment"))
    # Reference locked at step 10: free=0.010, contact=0.020 -> score=1.0
    c.update(make_eval(0.012, 0.010, 0.020), make_obj(0.30, 0.015), completed_epochs=2, step=10)
    # Candidate A: global MAE looks good (0.0102) because free dropped 20%, contact unchanged (0.020)
    # phase score = 0.5*(0.008/0.010) + 0.5*(0.020/0.020) = 0.90
    c.update(make_eval(0.0102, 0.008, 0.020), make_obj(0.31, 0.0155), completed_epochs=4, step=20)
    assert c.best["step"] == 20 and c.best["score"] == pytest.approx(0.90)
    # Candidate B: global MAE slightly higher (0.0105), free dropped 10%, contact dropped 25% (0.015)
    # phase score = 0.5*(0.009/0.010) + 0.5*(0.015/0.020) = 0.825 -> wins!
    c.update(make_eval(0.0105, 0.009, 0.015), make_obj(0.31, 0.0155), completed_epochs=6, step=30)
    assert c.best["step"] == 30 and c.best["score"] == pytest.approx(0.825)


def test_top_k_slot_reuse_step_gap_and_pruning_on_tightened_minimum():
    cfg = JointSelectionConfig(min_step=10, max_force_rel_degradation=0.20, max_moment_rel_degradation=0.20,
                               top_k=2, min_candidate_step_gap=10)
    c = JointSelectionController(cfg, ("force",))
    # Step 10 -> slot 0 (force=1.0, score=1.0)
    r1 = c.update(make_eval(1.0), {"force": 1.0}, completed_epochs=1, step=10)
    assert r1["saved_slot"] == 0
    # Step 15 (within gap=10 of step 10), better action -> replaces slot 0
    r2 = c.update(make_eval(0.9), {"force": 1.15}, completed_epochs=2, step=15)
    assert r2["saved_slot"] == 0 and r2["evicted_step"] == 10 and len(c.candidates) == 1
    # Step 18 (within gap=10 of step 15), worse action -> ignored
    r3 = c.update(make_eval(0.95), {"force": 1.0}, completed_epochs=3, step=18)
    assert r3["saved_slot"] is None and c.best["step"] == 15
    # Step 30 (>= gap=10 from step 15) with new force min 0.90!
    # Existing step 15 had force=1.15; relative to 0.90 that is +27.8% > 20% -> pruned!
    r4 = c.update(make_eval(0.92), {"force": 0.90}, completed_epochs=4, step=30)
    assert r4["pruned_steps"] == [15]
    assert c.best["step"] == 30 and len(c.candidates) == 1


def test_atomic_error_handling_exact_resume_and_corruption_rejection():
    cfg = JointSelectionConfig(min_step=10, top_k=2, min_candidate_step_gap=10)
    c = JointSelectionController(cfg, ("force", "moment"))
    c.update(make_eval(1.0, 1.0, 1.0), make_obj(0.40, 0.020), completed_epochs=1, step=10)
    before = c.state_dict()
    with pytest.raises(ValueError):
        c.update(make_eval(0.9, float("nan"), 0.9), make_obj(0.40, 0.020), completed_epochs=2, step=20)
    assert c.state_dict() == before

    # Exact resume matches uninterrupted run.
    restored = JointSelectionController(cfg, ("force", "moment"))
    restored.load_state_dict(json.loads(json.dumps(c.state_dict())))
    for step, ep, act, f, m in [(20, 2, 0.85, 0.42, 0.021), (35, 3, 0.80, 0.43, 0.022)]:
        for inst in (c, restored):
            inst.update(make_eval(act, act, act), make_obj(f, m), completed_epochs=ep, step=step)
        assert c.state_dict() == restored.state_dict()

    # Corrupted state rejected without mutating target.
    for damage in ("version", "config", "slot", "score", "gate", "order"):
        bad = deepcopy(c.state_dict())
        if damage == "version":
            bad["version"] = "wrong"
        elif damage == "config":
            bad["config"]["top_k"] = 99
        elif damage == "slot":
            bad["candidates"][0]["slot"] = 99
        elif damage == "score":
            bad["candidates"][0]["score"] = 123.456
        elif damage == "gate":
            bad["candidates"][0]["gated_values"]["force"] = 99.0
        elif damage == "order":
            bad["candidates"] = list(reversed(bad["candidates"]))
        target = JointSelectionController(cfg, ("force", "moment"))
        snap = target.state_dict()
        with pytest.raises(ValueError):
            target.load_state_dict(bad)
        assert target.state_dict() == snap


def test_resolve_joint_selection_config_strict_resume():
    cfg = JointSelectionConfig(min_step=100, max_force_rel_degradation=0.18)
    assert resolve_joint_selection_config(requested_enabled=False, requested_config=None, model_kind="contact") is None
    assert resolve_joint_selection_config(requested_enabled=True, requested_config=cfg, model_kind="contact") == cfg
    saved = {"joint_selection_config": cfg.to_dict()}
    assert resolve_joint_selection_config(requested_enabled=False, requested_config=None, model_kind="contact", saved_run_config=saved) == cfg
    with pytest.raises(ValueError, match="cannot enable"):
        resolve_joint_selection_config(requested_enabled=True, requested_config=cfg, model_kind="contact", saved_run_config={})
    with pytest.raises(ValueError, match="cannot change"):
        resolve_joint_selection_config(
            requested_enabled=True,
            requested_config=JointSelectionConfig(min_step=200),
            model_kind="contact",
            saved_run_config=saved,
        )
    with pytest.raises(ValueError, match="not supported for act"):
        resolve_joint_selection_config(requested_enabled=True, requested_config=cfg, model_kind="act")
