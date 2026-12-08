"""Force-conditioned visual cross-attention."""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import nn

from force_aware_act.models.act_aligned.config import ACTAlignedConfig
from force_aware_act.models.act_aligned.contracts import require_padding_mask
from force_aware_act.models.act_aligned.position_encoding import TokenTypeEmbedding


class ACTAlignedForceVisionFusion(nn.Module):
    """Attend from one online force feature into spatial visual tokens."""

    def __init__(self, config: ACTAlignedConfig) -> None:
        super().__init__()
        self.config = config
        self.cross_attention = nn.MultiheadAttention(
            config.d_model,
            config.nhead,
            dropout=config.dropout,
            batch_first=True,
        )

    def forward(
        self,
        online_force_feature: torch.Tensor,
        visual_tokens: torch.Tensor,
        *,
        visual_position: Optional[torch.Tensor] = None,
        visual_padding_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if not isinstance(return_attention, bool):
            raise ValueError("return_attention must be a bool")
        self._validate_inputs(
            online_force_feature,
            visual_tokens,
            visual_position,
            visual_padding_mask,
        )
        query = online_force_feature.unsqueeze(1)
        key = (
            visual_tokens
            if visual_position is None
            else visual_tokens + visual_position
        )
        attended, attention = self.cross_attention(
            query,
            key,
            visual_tokens,
            key_padding_mask=visual_padding_mask,
            need_weights=return_attention,
        )
        fused = attended[:, 0]
        if return_attention:
            return fused, attention
        return fused

    def _validate_inputs(
        self,
        online_force_feature: torch.Tensor,
        visual_tokens: torch.Tensor,
        visual_position: Optional[torch.Tensor],
        visual_padding_mask: Optional[torch.Tensor],
    ) -> None:
        if not isinstance(online_force_feature, torch.Tensor):
            raise TypeError("online_force_feature must be a torch.Tensor")
        if (
            online_force_feature.ndim != 2
            or online_force_feature.shape[-1] != self.config.d_model
        ):
            raise ValueError(
                "online_force_feature must have shape "
                f"[B, {self.config.d_model}]"
            )
        if not online_force_feature.is_floating_point():
            raise ValueError("online_force_feature must be floating point")
        if not isinstance(visual_tokens, torch.Tensor):
            raise TypeError("visual_tokens must be a torch.Tensor")
        expected_visual_shape = (
            online_force_feature.shape[0],
            self.config.visual_token_count,
            self.config.d_model,
        )
        if visual_tokens.shape != expected_visual_shape:
            raise ValueError(
                f"visual_tokens must have shape {expected_visual_shape}, "
                f"got {tuple(visual_tokens.shape)}"
            )
        if not visual_tokens.is_floating_point():
            raise ValueError("visual_tokens must be floating point")
        if visual_tokens.device != online_force_feature.device:
            raise ValueError(
                "visual_tokens must be on the same device as online_force_feature"
            )
        if visual_tokens.dtype != online_force_feature.dtype:
            raise ValueError(
                "visual_tokens must have the same dtype as online_force_feature"
            )
        if visual_position is not None:
            if not isinstance(visual_position, torch.Tensor):
                raise TypeError("visual_position must be a torch.Tensor")
            if visual_position.shape != visual_tokens.shape:
                raise ValueError(
                    "visual_position must have the same shape as visual_tokens"
                )
            if not visual_position.is_floating_point():
                raise ValueError("visual_position must be floating point")
            if (
                visual_position.device != visual_tokens.device
                or visual_position.dtype != visual_tokens.dtype
            ):
                raise ValueError(
                    "visual_position must share visual_tokens device and dtype"
                )
        if visual_padding_mask is not None:
            require_padding_mask(
                visual_padding_mask,
                name="visual_padding_mask",
                batch_size=visual_tokens.shape[0],
                sequence_length=visual_tokens.shape[1],
            )


class ACTAlignedRoleForceVisionFusion(nn.Module):
    """Attend from three role force queries into spatial visual tokens.

    Input queries: ``[B, 3, d_model]`` (``lateral, axial, moment``).
    Output fused tokens: ``[B, 3, d_model]``, plus optional ``[B, 3, N_vis]``
    per-role spatial attention maps.
    """

    def __init__(self, config: ACTAlignedConfig, *, num_roles: int = 3) -> None:
        super().__init__()
        self.config = config
        self.num_roles = int(num_roles)
        self.role_query_embedding = TokenTypeEmbedding(self.num_roles, config.d_model)
        self.cross_attention = nn.MultiheadAttention(
            config.d_model,
            config.nhead,
            dropout=config.dropout,
            batch_first=True,
        )

    def forward(
        self,
        role_force_features: torch.Tensor,
        visual_tokens: torch.Tensor,
        *,
        visual_position: Optional[torch.Tensor] = None,
        visual_padding_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if not isinstance(return_attention, bool):
            raise ValueError("return_attention must be a bool")
        self._validate_inputs(
            role_force_features,
            visual_tokens,
            visual_position,
            visual_padding_mask,
        )
        role_ids = torch.arange(self.num_roles, dtype=torch.long, device=role_force_features.device)
        role_pos = self.role_query_embedding(role_ids).to(dtype=role_force_features.dtype).unsqueeze(0)
        query = role_force_features + role_pos
        key = (
            visual_tokens
            if visual_position is None
            else visual_tokens + visual_position
        )
        attended, attention = self.cross_attention(
            query,
            key,
            visual_tokens,
            key_padding_mask=visual_padding_mask,
            need_weights=return_attention,
        )
        if return_attention:
            return attended, attention
        return attended

    def _validate_inputs(
        self,
        role_force_features: torch.Tensor,
        visual_tokens: torch.Tensor,
        visual_position: Optional[torch.Tensor],
        visual_padding_mask: Optional[torch.Tensor],
    ) -> None:
        if not isinstance(role_force_features, torch.Tensor):
            raise TypeError("role_force_features must be a torch.Tensor")
        if (
            role_force_features.ndim != 3
            or tuple(role_force_features.shape[1:]) != (self.num_roles, self.config.d_model)
        ):
            raise ValueError(
                f"role_force_features must have shape [B, {self.num_roles}, {self.config.d_model}]"
            )
        if not role_force_features.is_floating_point():
            raise ValueError("role_force_features must be floating point")
        if not isinstance(visual_tokens, torch.Tensor):
            raise TypeError("visual_tokens must be a torch.Tensor")
        expected_visual_shape = (
            role_force_features.shape[0],
            self.config.visual_token_count,
            self.config.d_model,
        )
        if visual_tokens.shape != expected_visual_shape:
            raise ValueError(
                f"visual_tokens must have shape {expected_visual_shape}, "
                f"got {tuple(visual_tokens.shape)}"
            )
        if not visual_tokens.is_floating_point():
            raise ValueError("visual_tokens must be floating point")
        if visual_tokens.device != role_force_features.device:
            raise ValueError("visual_tokens must be on the same device as role_force_features")
        if visual_tokens.dtype != role_force_features.dtype:
            raise ValueError("visual_tokens must have the same dtype as role_force_features")
        if visual_position is not None:
            if not isinstance(visual_position, torch.Tensor):
                raise TypeError("visual_position must be a torch.Tensor")
            if visual_position.shape != visual_tokens.shape:
                raise ValueError("visual_position must have the same shape as visual_tokens")
            if not visual_position.is_floating_point():
                raise ValueError("visual_position must be floating point")
            if visual_position.device != visual_tokens.device or visual_position.dtype != visual_tokens.dtype:
                raise ValueError("visual_position must share visual_tokens device and dtype")
        if visual_padding_mask is not None:
            require_padding_mask(
                visual_padding_mask,
                name="visual_padding_mask",
                batch_size=visual_tokens.shape[0],
                sequence_length=visual_tokens.shape[1],
            )
