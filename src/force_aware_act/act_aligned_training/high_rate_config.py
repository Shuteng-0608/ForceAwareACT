"""Training configuration for the native 500 Hz contact-CVAE stack."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any

from force_aware_act.act_aligned_training.config import ACTAlignedTrainingConfig


ACT_ALIGNED_HIGH_RATE_TRAINING_VERSION = (
    "act_aligned_highrate_conditional_cvae_training_v3"
)


@dataclass(frozen=True)
class ACTAlignedHighRateTrainingConfig(ACTAlignedTrainingConfig):
    """V3 objective with an explicit native-rate force reconstruction term."""

    training_version: str = ACT_ALIGNED_HIGH_RATE_TRAINING_VERSION
    high_rate_force_loss_weight: float = 0.5
    # Optional (lateral, axial, moment) role loss weights; None preserves legacy 6-axis mean.
    force_role_loss_weights: tuple[float, float, float] | None = None
    # Optional weight for 1st-order temporal diff in dual-granularity (roles_v3) loss; None preserves legacy.
    force_process_diff_weight: float | None = None

    def __post_init__(self) -> None:
        if self.training_version != ACT_ALIGNED_HIGH_RATE_TRAINING_VERSION:
            raise ValueError(
                "training_version must be "
                f"{ACT_ALIGNED_HIGH_RATE_TRAINING_VERSION!r}"
            )
        base_values = {
            field.name: getattr(self, field.name)
            for field in fields(ACTAlignedTrainingConfig)
            if field.name != "training_version"
        }
        # Reuse the mature v2 validation without accepting a v2 checkpoint as
        # a v3 training configuration.
        validated = ACTAlignedTrainingConfig(**base_values)
        object.__setattr__(self, "max_optimizer_steps", validated.max_optimizer_steps)
        value = self.high_rate_force_loss_weight
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("high_rate_force_loss_weight must be numeric")
        if value < 0:
            raise ValueError("high_rate_force_loss_weight must be non-negative")
        if self.force_role_loss_weights is not None:
            weights = self.force_role_loss_weights
            if (not isinstance(weights, (tuple, list)) or len(weights) != 3
                    or any(isinstance(w, bool) or not isinstance(w, (int, float))
                           or not math.isfinite(w) or w < 0 for w in weights)
                    or sum(weights) <= 0):
                raise ValueError("force_role_loss_weights must be 3 finite nonnegative numbers with positive sum")
            object.__setattr__(self, "force_role_loss_weights", tuple(float(w) for w in weights))
        if self.force_process_diff_weight is not None:
            dw = self.force_process_diff_weight
            if isinstance(dw, bool) or not isinstance(dw, (int, float)) or not math.isfinite(dw) or dw < 0:
                raise ValueError("force_process_diff_weight must be finite and non-negative")
            object.__setattr__(self, "force_process_diff_weight", float(dw))

    def checkpoint_metadata(self) -> dict[str, Any]:
        metadata = super().checkpoint_metadata()
        metadata.update(
            {
                "objective": (
                    "masked_action_l1"
                    "+force_weight*masked_interval_endpoint_force_l1"
                    "+high_rate_force_weight*interval_balanced_500hz_force_l1"
                    "+posterior_kl_weight*kl_q_standard_normal"
                    "+prior_match_weight*kl_stopgrad_q_p_conditional"
                ),
                "force_normalization_source": (
                    "all_native_rate_training_split_wrench_samples"
                ),
                "high_rate_force_reduction": (
                    "role_weighted_mean_valid_samples_per_interval_then_mean_valid_intervals"
                    if self.force_role_loss_weights is not None
                    else "mean_force_dims_then_mean_valid_samples_per_interval_"
                         "then_mean_valid_intervals"
                ),
            }
        )
        if self.force_role_loss_weights is not None:
            metadata["force_role_loss_weights"] = self.force_role_loss_weights
        if self.force_process_diff_weight is not None:
            metadata["force_process_diff_weight"] = self.force_process_diff_weight
        return metadata
