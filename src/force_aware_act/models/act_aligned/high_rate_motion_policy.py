"""Motion-CVAE control using native 500 Hz force intervals."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from force_aware_act.models.act_aligned.config import (
    ACT_ALIGNED_HIGH_RATE_MOTION_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_MOTION_V3_ARCHITECTURE_VERSION,
    ROLE_FORCE_V2_OR_V3_ARCHITECTURE_VERSIONS,
    ACTAlignedHighRateConfig,
)
from force_aware_act.models.act_aligned.contracts import (
    ROLE_V2_MOTION_POLICY_SPECIAL_TOKEN_NAMES,
)
from force_aware_act.models.act_aligned.fusion import (
    ACTAlignedRoleForceVisionFusion,
)
from force_aware_act.models.act_aligned.role_force import (
    RoleAdaptiveGate,
    RoleForceEncoder,
    RoleForceEncoderV2,
    RoleForceHeads,
    RoleForceHeadsV2,
    RoleForceHeadsV3,
)
from force_aware_act.models.act_aligned.high_rate_force import (
    ACTAlignedHighRateForceEncoder,
)
from force_aware_act.models.act_aligned.motion_policy import (
    ACTAlignedMotionCVAEControlPolicy,
)
from force_aware_act.models.act_aligned.online_force import (
    ACTAlignedOnlineForceIntervalEncoder,
    ACTAlignedRoleOnlineForceIntervalEncoder,
)
from force_aware_act.models.act_aligned.position_encoding import (
    TokenTypeEmbedding,
)


class ACTAlignedHighRateMotionCVAEPolicy(ACTAlignedMotionCVAEControlPolicy):
    """Replace the contact latent with ACT's action-only motion latent.

    Online force always follows the native-rate interval contract. Future
    force is a reconstruction target only and never enters the motion
    posterior, whose inputs remain exactly ``(qpos, action_chunk)``.
    """

    def __init__(self, config: Optional[ACTAlignedHighRateConfig] = None) -> None:
        nn.Module.__init__(self)
        self.config = config or ACTAlignedHighRateConfig.motion_control()
        config = self.config
        if config.architecture_version not in {
            ACT_ALIGNED_HIGH_RATE_MOTION_ARCHITECTURE_VERSION,
            ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION,
            ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION,
            ACT_ALIGNED_ROLE_MOTION_V3_ARCHITECTURE_VERSION,
        }:
            raise ValueError(
                "ACTAlignedHighRateMotionCVAEPolicy requires the native-rate "
                "motion architecture version"
            )
        self._initialize_common_modules(config)
        role_v1 = config.architecture_version == ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION
        role_v2 = config.architecture_version == ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION
        role_v3 = config.architecture_version == ACT_ALIGNED_ROLE_MOTION_V3_ARCHITECTURE_VERSION
        if role_v2 or role_v3:
            self.policy_special_token_names = ROLE_V2_MOTION_POLICY_SPECIAL_TOKEN_NAMES
            self.policy_special_position = TokenTypeEmbedding(
                len(ROLE_V2_MOTION_POLICY_SPECIAL_TOKEN_NAMES),
                config.d_model,
            )
            self.high_rate_force_encoder = RoleForceEncoderV2(config, include_posterior_fusion=False)
            self.online_force_encoder = ACTAlignedRoleOnlineForceIntervalEncoder(config)
            self.force_vision_fusion = ACTAlignedRoleForceVisionFusion(config)
            self.role_gate = RoleAdaptiveGate(config)
            self.force_head = RoleForceHeadsV3(config) if role_v3 else RoleForceHeadsV2(config)
        elif role_v1:
            self.high_rate_force_encoder = RoleForceEncoder(config)
            self.online_force_encoder = ACTAlignedOnlineForceIntervalEncoder(config)
            self.force_head = RoleForceHeads(config)
        else:
            self.high_rate_force_encoder = ACTAlignedHighRateForceEncoder(config)
            self.online_force_encoder = ACTAlignedOnlineForceIntervalEncoder(config)
            self.high_rate_force_head = nn.Linear(
                config.d_model,
                config.max_force_samples_per_interval * config.force_dim,
            )

    @property
    def _is_role_v2(self) -> bool:
        return self.config.architecture_version == ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION

    @property
    def _uses_role_online_v2(self) -> bool:
        return self.config.architecture_version in ROLE_FORCE_V2_OR_V3_ARCHITECTURE_VERSIONS

    def forward(
        self,
        images: torch.Tensor,
        qpos: torch.Tensor,
        online_force_intervals: torch.Tensor,
        online_force_relative_time: torch.Tensor,
        online_force_sample_padding_mask: torch.Tensor,
        online_force_interval_padding_mask: torch.Tensor,
        *,
        motion_latent_override: Optional[torch.Tensor] = None,
        return_intermediate_decoder: bool = False,
    ) -> Dict[str, Any]:
        """Deploy with an exact-zero motion latent unless explicitly overridden."""

        online = self._encode_online_high_rate(
            images,
            qpos,
            online_force_intervals,
            online_force_relative_time,
            online_force_sample_padding_mask,
            online_force_interval_padding_mask,
        )
        if motion_latent_override is None:
            motion_latent = qpos.new_zeros(qpos.shape[0], self.config.latent_dim)
            latent_source = "zero"
        else:
            self._validate_motion_latent_override(
                motion_latent_override,
                batch_size=qpos.shape[0],
                reference=qpos,
            )
            motion_latent = motion_latent_override
            latent_source = "override"
        decoded = self._decode(
            motion_latent,
            online,
            return_intermediate_decoder=return_intermediate_decoder,
        )
        return {
            **online,
            "z_motion": motion_latent,
            "motion_latent_source": latent_source,
            **decoded,
        }

    def forward_train(
        self,
        images: torch.Tensor,
        qpos: torch.Tensor,
        online_force_intervals: torch.Tensor,
        online_force_relative_time: torch.Tensor,
        online_force_sample_padding_mask: torch.Tensor,
        online_force_interval_padding_mask: torch.Tensor,
        action_chunk: torch.Tensor,
        *,
        action_padding_mask: Optional[torch.Tensor] = None,
        sample_posterior: bool = True,
        return_intermediate_decoder: bool = False,
    ) -> Dict[str, Any]:
        """Train with the official action-only posterior and native online force."""

        if not isinstance(sample_posterior, bool):
            raise ValueError("sample_posterior must be a bool")
        online = self._encode_online_high_rate(
            images,
            qpos,
            online_force_intervals,
            online_force_relative_time,
            online_force_sample_padding_mask,
            online_force_interval_padding_mask,
        )
        mean, log_variance, latent = self.encode_motion_posterior(
            qpos,
            action_chunk,
            padding_mask=action_padding_mask,
            sample=sample_posterior,
        )
        decoded = self._decode(
            latent,
            online,
            return_intermediate_decoder=return_intermediate_decoder,
        )
        return {
            **online,
            "mu_motion": mean,
            "logvar_motion": log_variance,
            "z_motion": latent,
            "motion_latent_source": "posterior",
            **decoded,
        }

    def _encode_online_high_rate(
        self,
        images: torch.Tensor,
        qpos: torch.Tensor,
        force_intervals: torch.Tensor,
        relative_time: torch.Tensor,
        sample_padding_mask: torch.Tensor,
        interval_padding_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        self._validate_online_context(images, qpos, force_intervals)
        if (
            force_intervals.ndim != 4
            or force_intervals.shape[1] != self.config.max_online_force_intervals
        ):
            raise ValueError(
                "online_force_intervals must have shape "
                f"[B, {self.config.max_online_force_intervals}, S, F]"
            )
        visual_tokens, visual_position = self.vision_backbone(images)
        qpos_token = self.qpos_adapter(qpos)
        if self._uses_role_online_v2:
            role_interval_tokens = self.high_rate_force_encoder(
                force_intervals,
                relative_time,
                sample_padding_mask,
                interval_padding_mask,
                sample_capacity=self.config.online_force_sample_capacity,
                output_mode="roles",
            )
            role_online_force = self.online_force_encoder(
                role_interval_tokens,
                interval_padding_mask=interval_padding_mask,
            )
            role_force_vision, role_visual_attention = self.force_vision_fusion(
                role_online_force,
                visual_tokens,
                visual_position=visual_position,
                return_attention=True,
            )
            gated_role_force, gated_role_vision, role_gates = self.role_gate(
                role_online_force,
                role_force_vision,
            )
            return {
                "visual_tokens": visual_tokens,
                "visual_position": visual_position,
                "visual_summary": visual_tokens.mean(dim=1),
                "qpos_token": qpos_token,
                "qpos_feature": qpos_token[:, 0],
                "online_force_interval_tokens": role_interval_tokens,
                "z_F_roles": role_online_force,
                "z_VF_roles": role_force_vision,
                "z_F_roles_gated": gated_role_force,
                "z_VF_roles_gated": gated_role_vision,
                "role_gates": role_gates,
                "role_visual_attention": role_visual_attention,
                "z_F_online": gated_role_force.mean(dim=1),
                "z_VF": gated_role_vision.mean(dim=1),
            }
        interval_tokens = self.high_rate_force_encoder(
            force_intervals,
            relative_time,
            sample_padding_mask,
            interval_padding_mask,
            sample_capacity=self.config.online_force_sample_capacity,
        )
        online_force = self.online_force_encoder(
            interval_tokens,
            interval_padding_mask=interval_padding_mask,
        )
        force_vision = self.force_vision_fusion(
            online_force,
            visual_tokens,
            visual_position=visual_position,
        )
        return {
            "visual_tokens": visual_tokens,
            "visual_position": visual_position,
            "visual_summary": visual_tokens.mean(dim=1),
            "qpos_token": qpos_token,
            "qpos_feature": qpos_token[:, 0],
            "online_force_interval_tokens": interval_tokens,
            "z_F_online": online_force,
            "z_VF": force_vision,
        }

    def _predict_force(self, force_hidden):
        if self.config.architecture_version in {
            ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION,
            ACT_ALIGNED_ROLE_MOTION_V2_ARCHITECTURE_VERSION,
            ACT_ALIGNED_ROLE_MOTION_V3_ARCHITECTURE_VERSION,
        }:
            return self.force_head(force_hidden)
        return super()._predict_force(force_hidden)

    def _assemble_role_v2_policy_input(
        self,
        *,
        motion_latent: torch.Tensor,
        online: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visual_tokens = online["visual_tokens"]
        visual_position = online["visual_position"]
        batch_size = visual_tokens.shape[0]
        motion_token = self.motion_latent_adapter(motion_latent)
        special_tokens = torch.cat(
            (
                motion_token,
                online["qpos_token"],
                online["z_F_roles_gated"],
                online["z_VF_roles_gated"],
            ),
            dim=1,
        )
        policy_tokens = torch.cat((special_tokens, visual_tokens), dim=1)
        special_ids = torch.arange(
            len(ROLE_V2_MOTION_POLICY_SPECIAL_TOKEN_NAMES),
            dtype=torch.long,
            device=policy_tokens.device,
        )
        special_position = (
            self.policy_special_position(special_ids)
            .to(dtype=policy_tokens.dtype)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )
        policy_position = torch.cat((special_position, visual_position), dim=1)
        expected_shape = (
            batch_size,
            self.config.policy_memory_token_count,
            self.config.d_model,
        )
        if policy_tokens.shape != expected_shape:
            raise RuntimeError(
                f"policy token assembly expected {expected_shape}, "
                f"got {tuple(policy_tokens.shape)}"
            )
        if policy_position.shape != expected_shape:
            raise RuntimeError(
                f"policy position assembly expected {expected_shape}, "
                f"got {tuple(policy_position.shape)}"
            )
        return policy_tokens, policy_position

    def _decode(
        self,
        motion_latent: torch.Tensor,
        online: Dict[str, torch.Tensor],
        *,
        return_intermediate_decoder: bool,
    ) -> Dict[str, torch.Tensor]:
        if self._uses_role_online_v2:
            policy_tokens, policy_position = self._assemble_role_v2_policy_input(
                motion_latent=motion_latent,
                online=online,
            )
            policy_memory = self.policy_encoder(policy_tokens, position=policy_position)
            decoder_output = self.query_decoder(
                policy_memory,
                memory_position=policy_position,
                return_intermediate=return_intermediate_decoder,
            )
            if return_intermediate_decoder:
                decoder_hidden = decoder_output[-1]
                decoder_intermediate = decoder_output
            else:
                decoder_hidden = decoder_output
                decoder_intermediate = None
            force_steps = self.config.force_prediction_len
            force_stride = self.config.force_action_stride
            if force_stride > 1:
                batch_size = decoder_hidden.shape[0]
                force_hidden = (
                    decoder_hidden[:, :force_steps * force_stride]
                    .reshape(batch_size, force_steps, force_stride, self.config.d_model)
                    .mean(dim=2)
                )
            elif force_steps < self.config.chunk_len:
                force_hidden = decoder_hidden[:, :force_steps]
            else:
                force_hidden = decoder_hidden
            outputs = {
                "policy_tokens": policy_tokens,
                "policy_position": policy_position,
                "policy_memory": policy_memory,
                "decoder_hidden": decoder_hidden,
                "pred_action": self.action_head(decoder_hidden),
                **self._predict_force(force_hidden),
            }
            if decoder_intermediate is not None:
                outputs["decoder_intermediate"] = decoder_intermediate
            return outputs
        outputs = super()._decode(
            motion_latent,
            online,
            return_intermediate_decoder=return_intermediate_decoder,
        )
        if self.config.architecture_version == ACT_ALIGNED_ROLE_MOTION_ARCHITECTURE_VERSION:
            return outputs
        batch_size = outputs["decoder_hidden"].shape[0]
        outputs["pred_force_highrate"] = self.high_rate_force_head(
            outputs["decoder_hidden"][:, :self.config.force_action_steps:self.config.force_action_stride]
        ).reshape(
            batch_size,
            self.config.force_prediction_len,
            self.config.max_force_samples_per_interval,
            self.config.force_dim,
        )
        return outputs
