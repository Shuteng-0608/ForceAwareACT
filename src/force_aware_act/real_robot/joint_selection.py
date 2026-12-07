"""Two-stage joint-constrained contact-policy selection with Top-K candidate tracking.

Stage 1 enforces unit-pure relative degradation gates on causal force/moment
objectives relative to each quantity's running validation minimum. Stage 2 ranks
eligible checkpoints using a locked-reference phase-balanced action objective
(free vs. contact windows, falling back to global action MAE when phase splits
are absent) while maintaining a step-separated Top-K candidate pool for Stage 3
offline loaded-anchor counterfactual verification.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

from .checkpoint import canonical, save_checkpoint


JOINT_SELECTION_CONFIG_VERSION = "real_robot_joint_selection_config_v1"
JOINT_SELECTION_STATE_VERSION = "real_robot_joint_selection_state_v1"
JOINT_CANDIDATE_MANIFEST_VERSION = "real_robot_joint_candidates_v1"


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_nonnegative(name: str, value: Any) -> float:
    if not _is_finite_number(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def _validate_positive(name: str, value: Any) -> float:
    if not _is_finite_number(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


@dataclass(frozen=True)
class JointSelectionConfig:
    """Contract for two-stage joint-constrained checkpoint selection."""

    min_step: int = 20000
    max_force_rel_degradation: float = 0.20
    max_moment_rel_degradation: float = 0.20
    contact_force_threshold_n: float = 1.5
    action_free_weight: float = 0.5
    action_contact_weight: float = 0.5
    top_k: int = 3
    min_candidate_step_gap: int = 3000
    checkpoint_name: str = "best_contact_joint.pt"
    version: str = JOINT_SELECTION_CONFIG_VERSION

    def __post_init__(self):
        if self.version != JOINT_SELECTION_CONFIG_VERSION:
            raise ValueError("unsupported joint selection config version")
        if type(self.min_step) is not int or self.min_step <= 0:
            raise ValueError("min_step must be a positive integer")
        _validate_nonnegative("max_force_rel_degradation", self.max_force_rel_degradation)
        _validate_nonnegative("max_moment_rel_degradation", self.max_moment_rel_degradation)
        _validate_positive("contact_force_threshold_n", self.contact_force_threshold_n)
        free_w = _validate_nonnegative("action_free_weight", self.action_free_weight)
        contact_w = _validate_nonnegative("action_contact_weight", self.action_contact_weight)
        if not math.isclose(free_w + contact_w, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("action_free_weight + action_contact_weight must equal 1.0")
        if type(self.top_k) is not int or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if type(self.min_candidate_step_gap) is not int or self.min_candidate_step_gap < 0:
            raise ValueError("min_candidate_step_gap must be a nonnegative integer")
        if not isinstance(self.checkpoint_name, str) or not self.checkpoint_name or "/" in self.checkpoint_name:
            raise ValueError("checkpoint_name must be a non-empty filename")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "JointSelectionConfig":
        if not isinstance(raw, dict):
            raise ValueError("joint selection config must be a dict")
        return cls(**raw)

    def max_degradation_for(self, metric_name: str) -> float:
        if metric_name in ("force", "torque"):
            return float(self.max_force_rel_degradation)
        if metric_name == "moment":
            return float(self.max_moment_rel_degradation)
        raise ValueError(f"unsupported gated metric: {metric_name}")


def gated_metric_names(model_kind: str, force_representation: str) -> tuple[str, ...]:
    """Return the physical force/moment objectives gated in Stage 1."""
    if model_kind == "act":
        raise ValueError("joint contact selection requires a force-aware model, not act")
    if force_representation == "end_effector_wrench6":
        return ("force", "moment")
    if force_representation in ("end_effector_force3", "flange_force3"):
        return ("force",)
    if force_representation == "joint_torque7":
        return ("torque",)
    raise ValueError(f"unsupported force representation for joint selection: {force_representation}")


def resolve_joint_selection_config(
    *,
    requested_enabled: bool,
    requested_config: JointSelectionConfig | None,
    model_kind: str,
    saved_run_config: dict[str, Any] | None = None,
) -> JointSelectionConfig | None:
    """Resolve joint selection config with strict resume identity checks."""
    saved_raw = (saved_run_config or {}).get("joint_selection_config")
    saved_config = JointSelectionConfig.from_dict(saved_raw) if saved_raw is not None else None
    if saved_run_config is not None:
        if requested_enabled and saved_config is None:
            raise ValueError("cannot enable joint selection when resuming a run without joint selection")
        if requested_enabled and requested_config is not None and canonical(requested_config.to_dict()) != canonical(saved_config.to_dict()):
            raise ValueError("cannot change joint_selection_config when resuming a checkpoint")
        return saved_config
    if not requested_enabled:
        return None
    if model_kind == "act":
        raise ValueError("joint contact selection is not supported for act")
    if requested_config is None:
        return JointSelectionConfig()
    return requested_config


def _relative_degradation(value: float, minimum: float) -> float:
    if minimum > 0.0:
        return (value - minimum) / minimum
    return 0.0 if value == 0.0 else float("inf")


class JointSelectionController:
    """Online Stage 1 + Stage 2 joint-constrained checkpoint selector.

    All validations run before mutating internal state so failed updates never
    leave partial state behind.
    """

    def __init__(self, config: JointSelectionConfig, gated_metrics: tuple[str, ...] | list[str]):
        if not isinstance(config, JointSelectionConfig):
            raise ValueError("config must be a JointSelectionConfig")
        gated = tuple(gated_metrics)
        if not gated or len(set(gated)) != len(gated):
            raise ValueError("gated_metrics must be a non-empty tuple of unique metric names")
        for name in gated:
            config.max_degradation_for(name)
        self.config = config
        self.gated_metrics = gated
        self.running_min: dict[str, dict[str, Any] | None] = {name: None for name in gated}
        self.score_mode: str | None = None
        self.score_reference: dict[str, Any] | None = None
        self.candidates: list[dict[str, Any]] = []
        self.last_validation_step: int = 0
        self.completed_epochs: int = 0
        self.last_update: dict[str, Any] | None = None

    @property
    def best(self) -> dict[str, Any] | None:
        return deepcopy(self.candidates[0]) if self.candidates else None

    def _validate_evaluated_inputs(
        self,
        evaluated: dict[str, Any],
        objective_values: dict[str, Any],
        *,
        completed_epochs: int,
        step: int,
    ) -> tuple[dict[str, float], float, float | None, float | None]:
        if type(step) is not int or step <= self.last_validation_step:
            raise ValueError("validation steps must strictly increase")
        if type(completed_epochs) is not int or completed_epochs < self.completed_epochs:
            raise ValueError("completed epochs must not decrease")
        gated_vals: dict[str, float] = {}
        for name in self.gated_metrics:
            if name not in objective_values:
                raise ValueError(f"joint selection requires objective value for {name}")
            gated_vals[name] = _validate_nonnegative(f"objective_values[{name}]", objective_values[name])
        action_global = _validate_nonnegative(
            "episode_macro_action_mae_rad", evaluated.get("episode_macro_action_mae_rad")
        )
        raw_free = evaluated.get("episode_macro_action_free_mae_rad")
        raw_contact = evaluated.get("episode_macro_action_contact_mae_rad")
        action_free = None if raw_free is None else _validate_nonnegative("episode_macro_action_free_mae_rad", raw_free)
        action_contact = None if raw_contact is None else _validate_nonnegative("episode_macro_action_contact_mae_rad", raw_contact)
        if self.score_mode == "phase_normalized" and step >= self.config.min_step:
            if action_free is None or action_contact is None:
                raise ValueError("phase_normalized joint selection requires finite free and contact action MAE")
        return gated_vals, action_global, action_free, action_contact

    def _compute_score(
        self,
        *,
        score_mode: str,
        score_reference: dict[str, Any],
        action_global: float,
        action_free: float | None,
        action_contact: float | None,
    ) -> float:
        if score_mode == "phase_normalized":
            assert action_free is not None and action_contact is not None
            return (
                self.config.action_free_weight * (action_free / score_reference["free"])
                + self.config.action_contact_weight * (action_contact / score_reference["contact"])
            )
        ref_global = score_reference["global"]
        return action_global / ref_global if ref_global > 0.0 else action_global

    def update(
        self,
        evaluated: dict[str, Any],
        objective_values: dict[str, Any],
        *,
        completed_epochs: int,
        step: int,
    ) -> dict[str, Any]:
        """Update running minima, Stage-1 gate, and Top-K pool.

        Returns an action dict describing what changed (including `saved_slot`,
        `best_changed`, `pruned_steps`, `gate_passed`, `score`, `rel_degradation`).
        """
        gated_vals, action_global, action_free, action_contact = self._validate_evaluated_inputs(
            evaluated, objective_values, completed_epochs=completed_epochs, step=step
        )

        # Compute next state without mutating until everything succeeds.
        next_min = deepcopy(self.running_min)
        for name, val in gated_vals.items():
            prev = next_min[name]
            if prev is None or val < prev["value"]:
                next_min[name] = {"value": val, "step": step, "epoch": completed_epochs}

        rel_deg = {
            name: _relative_degradation(gated_vals[name], next_min[name]["value"])
            for name in self.gated_metrics
        }

        next_score_mode = self.score_mode
        next_score_ref = deepcopy(self.score_reference)
        score: float | None = None
        if step >= self.config.min_step:
            if next_score_mode is None:
                if (
                    action_free is not None
                    and action_contact is not None
                    and action_free > 0.0
                    and action_contact > 0.0
                ):
                    next_score_mode = "phase_normalized"
                    next_score_ref = {"free": action_free, "contact": action_contact, "step": step}
                else:
                    next_score_mode = "global_action"
                    next_score_ref = {"global": action_global, "step": step}
            score = self._compute_score(
                score_mode=next_score_mode,
                score_reference=next_score_ref,
                action_global=action_global,
                action_free=action_free,
                action_contact=action_contact,
            )

        # Re-check existing candidates against updated running minima.
        prev_best_id = (self.candidates[0]["slot"], self.candidates[0]["step"]) if self.candidates else None
        surviving: list[dict[str, Any]] = []
        pruned_steps: list[int] = []
        for cand in self.candidates:
            cand_copy = deepcopy(cand)
            cand_rel = {
                name: _relative_degradation(cand_copy["gated_values"][name], next_min[name]["value"])
                for name in self.gated_metrics
            }
            if all(cand_rel[name] <= self.config.max_degradation_for(name) for name in self.gated_metrics):
                cand_copy["gated_rel_degradation_current"] = cand_rel
                surviving.append(cand_copy)
            else:
                pruned_steps.append(cand_copy["step"])

        gate_passed = (
            step >= self.config.min_step
            and all(rel_deg[name] <= self.config.max_degradation_for(name) for name in self.gated_metrics)
        )

        saved_slot: int | None = None
        evicted_step: int | None = None
        if gate_passed:
            assert score is not None and next_score_mode is not None
            new_entry = {
                "slot": -1,
                "step": step,
                "epoch": completed_epochs,
                "score": float(score),
                "score_mode": next_score_mode,
                "action_mae_rad": float(action_global),
                "action_free_mae_rad": None if action_free is None else float(action_free),
                "action_contact_mae_rad": None if action_contact is None else float(action_contact),
                "gated_values": dict(gated_vals),
                "gated_rel_degradation_at_selection": dict(rel_deg),
                "gated_rel_degradation_current": dict(rel_deg),
                "checkpoint": self.config.checkpoint_name,
            }
            nearby_indices = [
                idx for idx, item in enumerate(surviving)
                if abs(step - item["step"]) < self.config.min_candidate_step_gap
            ]
            if nearby_indices:
                # Strictly increasing step + maintained invariant => replace only if better than all nearby.
                if all(new_entry["score"] < surviving[idx]["score"] for idx in nearby_indices):
                    reuse_slot = surviving[nearby_indices[0]]["slot"]
                    for idx in sorted(nearby_indices, reverse=True):
                        evicted_step = surviving[idx]["step"]
                        surviving.pop(idx)
                    new_entry["slot"] = reuse_slot
                    new_entry["slot_checkpoint"] = f"joint_candidates/slot_{reuse_slot}.pt"
                    surviving.append(new_entry)
                    saved_slot = reuse_slot
            else:
                if len(surviving) < self.config.top_k:
                    used_slots = {item["slot"] for item in surviving}
                    free_slot = next(s for s in range(self.config.top_k) if s not in used_slots)
                    new_entry["slot"] = free_slot
                    new_entry["slot_checkpoint"] = f"joint_candidates/slot_{free_slot}.pt"
                    surviving.append(new_entry)
                    saved_slot = free_slot
                else:
                    worst_idx = max(
                        range(len(surviving)),
                        key=lambda idx: (surviving[idx]["score"], surviving[idx]["step"]),
                    )
                    if new_entry["score"] < surviving[worst_idx]["score"]:
                        reuse_slot = surviving[worst_idx]["slot"]
                        evicted_step = surviving[worst_idx]["step"]
                        surviving.pop(worst_idx)
                        new_entry["slot"] = reuse_slot
                        new_entry["slot_checkpoint"] = f"joint_candidates/slot_{reuse_slot}.pt"
                        surviving.append(new_entry)
                        saved_slot = reuse_slot

        surviving.sort(key=lambda item: (item["score"], item["step"]))
        new_best_id = (surviving[0]["slot"], surviving[0]["step"]) if surviving else None
        best_changed = new_best_id != prev_best_id

        # Commit validated transition.
        self.running_min = next_min
        self.score_mode = next_score_mode
        self.score_reference = next_score_ref
        self.candidates = surviving
        self.last_validation_step = step
        self.completed_epochs = completed_epochs

        report = {
            "step": step,
            "epoch": completed_epochs,
            "eligible_step": step >= self.config.min_step,
            "gate_passed": gate_passed,
            "score": score,
            "score_mode": self.score_mode,
            "action_mae_rad": float(action_global),
            "action_free_mae_rad": action_free,
            "action_contact_mae_rad": action_contact,
            "gated_values": dict(gated_vals),
            "gated_running_min": deepcopy(self.running_min),
            "gated_rel_degradation": dict(rel_deg),
            "saved_slot": saved_slot,
            "evicted_step": evicted_step,
            "pruned_steps": pruned_steps,
            "best_changed": best_changed,
            "best": self.best,
            "candidate_count": len(self.candidates),
        }
        self.last_update = deepcopy(report)
        return report

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": JOINT_SELECTION_STATE_VERSION,
            "config": self.config.to_dict(),
            "gated_metrics": list(self.gated_metrics),
            "running_min": deepcopy(self.running_min),
            "score_mode": self.score_mode,
            "score_reference": deepcopy(self.score_reference),
            "candidates": deepcopy(self.candidates),
            "last_validation_step": self.last_validation_step,
            "completed_epochs": self.completed_epochs,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("version") != JOINT_SELECTION_STATE_VERSION:
            raise ValueError("invalid joint selection state version")
        if canonical(state.get("config")) != canonical(self.config.to_dict()):
            raise ValueError("joint selection checkpoint configuration differs")
        if tuple(state.get("gated_metrics", ())) != self.gated_metrics:
            raise ValueError("joint selection checkpoint gated metrics differ")
        step = state.get("last_validation_step")
        epoch = state.get("completed_epochs")
        if type(step) is not int or step < 0 or type(epoch) is not int or epoch < 0:
            raise ValueError("invalid joint selection checkpoint progress")

        saved_min = state.get("running_min")
        if not isinstance(saved_min, dict) or set(saved_min) != set(self.gated_metrics):
            raise ValueError("invalid joint selection running_min")
        validated_min: dict[str, dict[str, Any] | None] = {}
        for name in self.gated_metrics:
            item = saved_min[name]
            if step == 0:
                if item is not None:
                    raise ValueError("uninitialized joint selection checkpoint must have null running_min")
                validated_min[name] = None
            else:
                if not isinstance(item, dict):
                    raise ValueError(f"missing running_min for {name}")
                val = _validate_nonnegative(f"running_min[{name}].value", item.get("value"))
                mstep, mepoch = item.get("step"), item.get("epoch")
                if type(mstep) is not int or not 0 < mstep <= step:
                    raise ValueError(f"invalid running_min step for {name}")
                if type(mepoch) is not int or not 0 <= mepoch <= epoch:
                    raise ValueError(f"invalid running_min epoch for {name}")
                validated_min[name] = {"value": val, "step": mstep, "epoch": mepoch}

        score_mode = state.get("score_mode")
        score_ref = state.get("score_reference")
        if step < self.config.min_step:
            if score_mode is not None or score_ref is not None:
                raise ValueError("joint selection score reference set before min_step")
        elif score_mode is not None:
            if score_mode == "phase_normalized":
                if not isinstance(score_ref, dict):
                    raise ValueError("invalid phase_normalized score reference")
                _validate_positive("score_reference.free", score_ref.get("free"))
                _validate_positive("score_reference.contact", score_ref.get("contact"))
                rstep = score_ref.get("step")
                if type(rstep) is not int or not self.config.min_step <= rstep <= step:
                    raise ValueError("invalid score_reference step")
            elif score_mode == "global_action":
                if not isinstance(score_ref, dict):
                    raise ValueError("invalid global_action score reference")
                _validate_nonnegative("score_reference.global", score_ref.get("global"))
                rstep = score_ref.get("step")
                if type(rstep) is not int or not self.config.min_step <= rstep <= step:
                    raise ValueError("invalid score_reference step")
            else:
                raise ValueError("unknown joint selection score_mode")

        saved_cands = state.get("candidates")
        if not isinstance(saved_cands, list) or len(saved_cands) > self.config.top_k:
            raise ValueError("invalid joint selection candidate pool")
        used_slots = set()
        validated_cands: list[dict[str, Any]] = []
        for cand in saved_cands:
            if not isinstance(cand, dict):
                raise ValueError("invalid joint selection candidate entry")
            slot = cand.get("slot")
            cstep = cand.get("step")
            cepoch = cand.get("epoch")
            if type(slot) is not int or not 0 <= slot < self.config.top_k or slot in used_slots:
                raise ValueError("invalid or duplicate joint selection slot")
            used_slots.add(slot)
            if type(cstep) is not int or not self.config.min_step <= cstep <= step:
                raise ValueError("invalid joint selection candidate step")
            if type(cepoch) is not int or not 0 <= cepoch <= epoch:
                raise ValueError("invalid joint selection candidate epoch")
            if cand.get("slot_checkpoint") != f"joint_candidates/slot_{slot}.pt":
                raise ValueError("invalid joint selection slot checkpoint path")
            if cand.get("checkpoint") != self.config.checkpoint_name:
                raise ValueError("invalid joint selection checkpoint name")
            if cand.get("score_mode") != score_mode or score_mode is None or score_ref is None:
                raise ValueError("joint selection candidate score_mode disagrees with controller")
            c_act = _validate_nonnegative("candidate.action_mae_rad", cand.get("action_mae_rad"))
            c_free = None if cand.get("action_free_mae_rad") is None else _validate_nonnegative("candidate.action_free_mae_rad", cand.get("action_free_mae_rad"))
            c_cont = None if cand.get("action_contact_mae_rad") is None else _validate_nonnegative("candidate.action_contact_mae_rad", cand.get("action_contact_mae_rad"))
            c_score = _validate_nonnegative("candidate.score", cand.get("score"))
            expected_score = self._compute_score(
                score_mode=score_mode,
                score_reference=score_ref,
                action_global=c_act,
                action_free=c_free,
                action_contact=c_cont,
            )
            if not math.isclose(expected_score, c_score, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError("joint selection candidate score disagrees with components")
            gvals = cand.get("gated_values")
            if not isinstance(gvals, dict) or set(gvals) != set(self.gated_metrics):
                raise ValueError("invalid joint selection candidate gated_values")
            for name in self.gated_metrics:
                gval = _validate_nonnegative(f"candidate.gated_values[{name}]", gvals[name])
                if gval < validated_min[name]["value"] - 1e-15:
                    raise ValueError("candidate gated value is below running minimum")
                rel = _relative_degradation(gval, validated_min[name]["value"])
                if rel > self.config.max_degradation_for(name) + 1e-12:
                    raise ValueError("candidate violates joint selection degradation gate")
            validated_cands.append(deepcopy(cand))

        expected_order = sorted(validated_cands, key=lambda item: (item["score"], item["step"]))
        if [c["step"] for c in validated_cands] != [c["step"] for c in expected_order]:
            raise ValueError("joint selection candidates are not sorted by score")

        self.running_min = validated_min
        self.score_mode = score_mode
        self.score_reference = deepcopy(score_ref)
        self.candidates = validated_cands
        self.last_validation_step = step
        self.completed_epochs = epoch
        self.last_update = None


def restore_joint_selection_controller(payload: dict[str, Any]) -> JointSelectionController | None:
    """Validate and reconstruct JointSelectionController before mutating model state."""
    run = payload["run_config"]
    raw_cfg = run.get("joint_selection_config")
    if raw_cfg is None:
        return None
    config = JointSelectionConfig.from_dict(raw_cfg)
    gated = gated_metric_names(payload["model_kind"], payload["data_config"]["force_representation"])
    controller = JointSelectionController(config, gated)
    state = payload.get("joint_selection_state")
    if not isinstance(state, dict):
        raise ValueError("checkpoint missing joint_selection_state")
    controller.load_state_dict(state)
    if controller.last_validation_step > payload["global_step"]:
        raise ValueError("joint selection checkpoint state is newer than model")
    return controller


def _atomic_hardlink(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".writing")
    temporary.unlink(missing_ok=True)
    os.link(source, temporary)
    os.replace(temporary, target)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def sync_joint_candidate_files(
    output_dir: Path,
    controller: JointSelectionController,
    update_report: dict[str, Any],
    *,
    model,
    optimizer,
    sampler,
    step: int,
    metadata: dict[str, Any],
    contact_latent_mode: str | None = None,
) -> None:
    """Persist slot checkpoints, best_contact_joint.pt hardlink, and manifest atomically."""
    output_dir = Path(output_dir)
    candidates_dir = output_dir / "joint_candidates"
    saved_slot = update_report["saved_slot"]
    if saved_slot is not None:
        slot_entry = next(c for c in controller.candidates if c["slot"] == saved_slot)
        selection_meta = {"objective": "contact_joint", **slot_entry}
        if contact_latent_mode is not None:
            selection_meta["contact_latent_mode"] = contact_latent_mode
        save_checkpoint(
            candidates_dir / f"slot_{saved_slot}.pt",
            model=model,
            optimizer=optimizer,
            sampler=sampler,
            global_step=step,
            metadata={**metadata, "checkpoint_selection": selection_meta},
        )
    if update_report["best_changed"] and controller.best is not None:
        best_slot_path = candidates_dir / f"slot_{controller.best['slot']}.pt"
        _atomic_hardlink(best_slot_path, output_dir / controller.config.checkpoint_name)
    if saved_slot is not None or update_report["best_changed"] or update_report["pruned_steps"]:
        manifest = {
            "version": JOINT_CANDIDATE_MANIFEST_VERSION,
            "config": controller.config.to_dict(),
            "last_validation_step": controller.last_validation_step,
            "completed_epochs": controller.completed_epochs,
            "score_mode": controller.score_mode,
            "score_reference": controller.score_reference,
            "running_min": controller.running_min,
            "best": controller.best,
            "candidates": controller.candidates,
        }
        _write_json_atomic(candidates_dir / "manifest.json", manifest)
