"""ACT-aligned contact-CVAE with native 500 Hz force intervals."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from force_aware_act.models.act_aligned.config import (
    ACTAlignedHighRateConfig,
    ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION,
    ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION,
    ROLE_FORCE_V2_OR_V3_ARCHITECTURE_VERSIONS,
)
from force_aware_act.models.act_aligned.contracts import (
    ROLE_V2_POLICY_SPECIAL_TOKEN_NAMES,
)
from force_aware_act.models.act_aligned.role_force import (
    RoleAdaptiveGate,
    RoleForceEncoder,
    RoleForceEncoderV2,
    RoleForceHeads,
    RoleForceHeadsV2,
    RoleForceHeadsV3,
)
from force_aware_act.models.act_aligned.contact_latent import (
    ACTAlignedHighRateContactPosterior,
    ACTAlignedRoleContactPosterior,
    ACTAlignedRoleContactPrior,
)
from force_aware_act.models.act_aligned.fusion import (
    ACTAlignedRoleForceVisionFusion,
)
from force_aware_act.models.act_aligned.high_rate_force import (
    ACTAlignedHighRateForceEncoder,
)
from force_aware_act.models.act_aligned.online_force import (
    ACTAlignedOnlineForceIntervalEncoder,
    ACTAlignedRoleOnlineForceIntervalEncoder,
)
from force_aware_act.models.act_aligned.position_encoding import (
    TokenTypeEmbedding,
)
from force_aware_act.models.act_aligned.policy import ACTAlignedContactCVAEPolicy


class ACTAlignedHighRateContactCVAEPolicy(ACTAlignedContactCVAEPolicy):
    """V2 policy with one shared local encoder for online and future force."""

    def __init__(self, config: Optional[ACTAlignedHighRateConfig] = None) -> None:
        nn.Module.__init__(self)
        self.config = config or ACTAlignedHighRateConfig.canonical_act()
        config = self.config
        self._initialize_common_modules(config)
        role_v1 = config.architecture_version == ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION
        role_v2 = config.architecture_version == ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION
        role_v3 = config.architecture_version == ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION
        if role_v3:
            self.policy_special_token_names = ROLE_V2_POLICY_SPECIAL_TOKEN_NAMES
            self.policy_special_position = TokenTypeEmbedding(
                len(ROLE_V2_POLICY_SPECIAL_TOKEN_NAMES),
                config.d_model,
            )
            self.high_rate_force_encoder = RoleForceEncoderV2(config, include_posterior_fusion=False)
            self.posterior_force_encoder = RoleForceEncoderV2(config, include_posterior_fusion=False)
            self.online_force_encoder = ACTAlignedRoleOnlineForceIntervalEncoder(config)
            self.force_vision_fusion = ACTAlignedRoleForceVisionFusion(config)
            self.role_gate = RoleAdaptiveGate(config)
            self.contact_posterior = ACTAlignedRoleContactPosterior(config)
            self.contact_prior = ACTAlignedRoleContactPrior(config)
            self.force_head = RoleForceHeadsV3(config)
        elif role_v2:
            self.contact_posterior = ACTAlignedHighRateContactPosterior(config)
            self.policy_special_token_names = ROLE_V2_POLICY_SPECIAL_TOKEN_NAMES
            self.policy_special_position = TokenTypeEmbedding(
                len(ROLE_V2_POLICY_SPECIAL_TOKEN_NAMES),
                config.d_model,
            )
            self.high_rate_force_encoder = RoleForceEncoderV2(config, include_posterior_fusion=True)
            self.online_force_encoder = ACTAlignedRoleOnlineForceIntervalEncoder(config)
            self.force_vision_fusion = ACTAlignedRoleForceVisionFusion(config)
            self.role_gate = RoleAdaptiveGate(config)
            self.contact_prior = ACTAlignedRoleContactPrior(config)
            self.force_head = RoleForceHeadsV2(config)
        elif role_v1:
            self.contact_posterior = ACTAlignedHighRateContactPosterior(config)
            self.high_rate_force_encoder = RoleForceEncoder(config)
            self.online_force_encoder = ACTAlignedOnlineForceIntervalEncoder(config)
            self.force_head = RoleForceHeads(config)
        else:
            self.contact_posterior = ACTAlignedHighRateContactPosterior(config)
            self.high_rate_force_encoder = ACTAlignedHighRateForceEncoder(config)
            self.online_force_encoder = ACTAlignedOnlineForceIntervalEncoder(config)
            self.high_rate_force_head = nn.Linear(
                config.d_model,
                config.max_force_samples_per_interval * config.force_dim,
            )

    @property
    def _is_role_v2(self) -> bool:
        return self.config.architecture_version == ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION

    @property
    def _is_role_v3(self) -> bool:
        return self.config.architecture_version == ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION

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
        contact_latent_mode: str = "zero",
        deterministic_prior: bool = True,
        contact_latent_override: Optional[torch.Tensor] = None,
        return_intermediate_decoder: bool = False,
    ) -> Dict[str, Any]:
        if contact_latent_mode not in {"zero", "prior"}:
            raise ValueError("contact_latent_mode must be 'zero' or 'prior'")
        if not isinstance(deterministic_prior, bool):
            raise ValueError("deterministic_prior must be a bool")
        online = self._encode_online_high_rate(
            images,
            qpos,
            online_force_intervals,
            online_force_relative_time,
            online_force_sample_padding_mask,
            online_force_interval_padding_mask,
        )
        prior_force = online["z_F_roles_gated"] if self._uses_role_online_v2 else online["z_F_online"]
        prior_vision = online["z_VF_roles_gated"] if self._uses_role_online_v2 else online["z_VF"]
        prior_mean, prior_log_variance, prior_latent = self.contact_prior(
            online["qpos_feature"],
            prior_force,
            prior_vision,
            online["visual_summary"],
            deterministic=(
                True
                if contact_latent_override is not None
                or contact_latent_mode == "zero"
                else deterministic_prior
            ),
        )
        if contact_latent_override is not None:
            self._validate_contact_latent_override(
                contact_latent_override,
                batch_size=qpos.shape[0],
                reference=qpos,
            )
            contact_latent = contact_latent_override
            latent_source = "override"
        elif contact_latent_mode == "zero":
            contact_latent = qpos.new_zeros(qpos.shape[0], self.config.latent_dim)
            latent_source = "zero"
        else:
            contact_latent = prior_latent
            latent_source = "prior_mean" if deterministic_prior else "prior_sample"
        decoded = self._decode(
            contact_latent,
            online,
            return_intermediate_decoder=return_intermediate_decoder,
        )
        return {
            **online,
            "mu_contact_prior": prior_mean,
            "logvar_contact_prior": prior_log_variance,
            "z_contact_prior": prior_latent,
            "z_contact": contact_latent,
            "contact_latent_source": latent_source,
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
        future_force_intervals: torch.Tensor,
        future_force_relative_time: torch.Tensor,
        future_force_sample_padding_mask: torch.Tensor,
        future_force_interval_padding_mask: torch.Tensor,
        *,
        action_padding_mask: Optional[torch.Tensor] = None,
        sample_posterior: bool = True,
        return_intermediate_decoder: bool = False,
    ) -> Dict[str, Any]:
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
        if self._is_role_v3:
            future_force_tokens = self.posterior_force_encoder(
                future_force_intervals,
                future_force_relative_time,
                future_force_sample_padding_mask,
                future_force_interval_padding_mask,
                output_mode="roles",
            )
            (
                posterior_mean,
                posterior_log_variance,
                posterior_latent,
                posterior_role_gates,
            ) = self.contact_posterior(
                qpos,
                action_chunk,
                future_force_tokens,
                action_padding_mask=action_padding_mask,
                future_force_interval_padding_mask=(
                    future_force_interval_padding_mask
                ),
                sample=sample_posterior,
            )
        else:
            future_kwargs = {"output_mode": "posterior"} if self._is_role_v2 else {}
            future_force_tokens = self.high_rate_force_encoder(
                future_force_intervals,
                future_force_relative_time,
                future_force_sample_padding_mask,
                future_force_interval_padding_mask,
                **future_kwargs,
            )
            posterior_mean, posterior_log_variance, posterior_latent = (
                self.contact_posterior(
                    qpos,
                    action_chunk,
                    future_force_tokens,
                    action_padding_mask=action_padding_mask,
                    future_force_interval_padding_mask=(
                        future_force_interval_padding_mask
                    ),
                    sample=sample_posterior,
                )
            )
            posterior_role_gates = None
        # Prior matching is intentionally isolated from all shared encoders.
        prior_force = online["z_F_roles_gated"] if self._uses_role_online_v2 else online["z_F_online"]
        prior_vision = online["z_VF_roles_gated"] if self._uses_role_online_v2 else online["z_VF"]
        prior_mean, prior_log_variance, prior_latent = self.contact_prior(
            online["qpos_feature"].detach(),
            prior_force.detach(),
            prior_vision.detach(),
            online["visual_summary"].detach(),
            deterministic=not sample_posterior,
        )
        decoded = self._decode(
            posterior_latent,
            online,
            return_intermediate_decoder=return_intermediate_decoder,
        )
        extra = {"posterior_role_gates": posterior_role_gates} if posterior_role_gates is not None else {}
        return {
            **online,
            **extra,
            "future_force_interval_tokens": future_force_tokens,
            "mu_contact": posterior_mean,
            "logvar_contact": posterior_log_variance,
            "z_contact_posterior": posterior_latent,
            "mu_contact_prior": prior_mean,
            "logvar_contact_prior": prior_log_variance,
            "z_contact_prior": prior_latent,
            "z_contact": posterior_latent,
            "contact_latent_source": "posterior",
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
        expected_intervals = self.config.max_online_force_intervals
        if force_intervals.ndim != 4 or force_intervals.shape[1] != expected_intervals:
            raise ValueError(
                "online_force_intervals must have shape "
                f"[B, {expected_intervals}, S, F]"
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
                "force_last": self._last_valid_force(force_intervals, sample_padding_mask),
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

    @staticmethod
    def _last_valid_force(force_intervals, sample_padding_mask):
        """Newest causally valid native-rate wrench sample, [B, F] (zeros if none valid)."""
        values = force_intervals.flatten(1, 2)
        valid = ~sample_padding_mask.flatten(1, 2)
        positions = torch.arange(values.shape[1], device=values.device).expand(valid.shape)
        last = positions.masked_fill(~valid, -1).amax(1)
        picked = values[torch.arange(len(values), device=values.device), last.clamp_min(0)]
        return picked * (last >= 0).unsqueeze(-1).to(picked.dtype)

    def _predict_force(self, force_hidden, force_last=None):
        if self.config.architecture_version == ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION:
            return self.force_head(force_hidden, force_last=force_last)
        if self.config.architecture_version in {
            ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION,
            ACT_ALIGNED_ROLE_FORCE_V2_ARCHITECTURE_VERSION,
            ACT_ALIGNED_ROLE_FORCE_V3_ARCHITECTURE_VERSION,
        }:
            return self.force_head(force_hidden)
        return super()._predict_force(force_hidden)

    def _assemble_role_v2_policy_input(
        self,
        *,
        contact_latent: torch.Tensor,
        online: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visual_tokens = online["visual_tokens"]
        visual_position = online["visual_position"]
        batch_size = visual_tokens.shape[0]
        contact_token = self.contact_latent_adapter(contact_latent)
        special_tokens = torch.cat(
            (
                contact_token,
                online["qpos_token"],
                online["z_F_roles_gated"],
                online["z_VF_roles_gated"],
            ),
            dim=1,
        )
        policy_tokens = torch.cat((special_tokens, visual_tokens), dim=1)
        special_ids = torch.arange(
            len(ROLE_V2_POLICY_SPECIAL_TOKEN_NAMES),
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
        contact_latent: torch.Tensor,
        online: Dict[str, torch.Tensor],
        *,
        return_intermediate_decoder: bool,
    ) -> Dict[str, torch.Tensor]:
        if self._uses_role_online_v2:
            policy_tokens, policy_position = self._assemble_role_v2_policy_input(
                contact_latent=contact_latent,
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
            if bool(getattr(self.config, "decoupled_force_queries", False)):
                force_hidden = self.query_decoder.decode_force_queries(
                    policy_memory,
                    memory_position=policy_position,
                    return_intermediate=False,
                )
            else:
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
                **self._predict_force(force_hidden, force_last=online.get("force_last")),
            }
            if decoder_intermediate is not None:
                outputs["decoder_intermediate"] = decoder_intermediate
            return outputs
        outputs = super()._decode(
            contact_latent,
            online,
            return_intermediate_decoder=return_intermediate_decoder,
        )
        if self.config.architecture_version == ACT_ALIGNED_ROLE_FORCE_ARCHITECTURE_VERSION:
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
