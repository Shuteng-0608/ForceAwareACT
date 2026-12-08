"""Causal historical-force encoding with an ACT-depth Transformer."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from force_aware_act.models.act_aligned.config import (
    ACTAlignedConfig,
    ACTAlignedHighRateConfig,
)
from force_aware_act.models.act_aligned.contracts import require_padding_mask
from force_aware_act.models.act_aligned.position_encoding import (
    SinusoidalSequencePositionEncoding,
    TokenTypeEmbedding,
)
from force_aware_act.models.act_aligned.token_adapters import ForceTokenAdapter
from force_aware_act.models.act_aligned.transformer import ACTTransformerEncoder


FORCE_CLS_TYPE = 0
FORCE_SAMPLE_TYPE = 1


class ACTAlignedOnlineForceEncoder(nn.Module):
    """Map a fixed causal force window to one online force feature.

    Input: ``[B, force_window_len, force_dim]``
    Output: ``[B, d_model]``
    """

    def __init__(self, config: ACTAlignedConfig) -> None:
        super().__init__()
        self.config = config
        self.force_adapter = ForceTokenAdapter(config.force_dim, config.d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.sequence_position = SinusoidalSequencePositionEncoding(
            config.force_encoder_token_count,
            config.d_model,
        )
        self.token_type = TokenTypeEmbedding(2, config.d_model)
        self.encoder = ACTTransformerEncoder(config)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(
        self,
        force_history: torch.Tensor,
        *,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_inputs(force_history, padding_mask)
        batch_size = force_history.shape[0]
        force_tokens = self.force_adapter(force_history)
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_token, force_tokens), dim=1)

        type_ids = torch.full(
            (self.config.force_encoder_token_count,),
            FORCE_SAMPLE_TYPE,
            dtype=torch.long,
            device=tokens.device,
        )
        type_ids[0] = FORCE_CLS_TYPE
        position = self.sequence_position(tokens) + self.token_type(type_ids).unsqueeze(0)
        encoder_padding_mask = None
        if padding_mask is not None:
            cls_mask = torch.zeros(
                batch_size,
                1,
                dtype=torch.bool,
                device=padding_mask.device,
            )
            encoder_padding_mask = torch.cat((cls_mask, padding_mask), dim=1)

        encoded = self.encoder(
            tokens,
            position=position,
            padding_mask=encoder_padding_mask,
        )
        return encoded[:, 0]

    def _validate_inputs(
        self,
        force_history: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
    ) -> None:
        if not isinstance(force_history, torch.Tensor):
            raise TypeError("force_history must be a torch.Tensor")
        expected_shape = (
            self.config.force_window_len,
            self.config.force_dim,
        )
        if force_history.ndim != 3 or tuple(force_history.shape[1:]) != expected_shape:
            raise ValueError(
                "force_history must have shape "
                f"[B, {expected_shape[0]}, {expected_shape[1]}], "
                f"got {tuple(force_history.shape)}"
            )
        if not force_history.is_floating_point():
            raise ValueError("force_history must be floating point")
        if padding_mask is not None:
            require_padding_mask(
                padding_mask,
                name="padding_mask",
                batch_size=force_history.shape[0],
                sequence_length=self.config.force_window_len,
            )


class ACTAlignedOnlineForceIntervalEncoder(nn.Module):
    """Aggregate encoded high-rate intervals into one online force feature."""

    def __init__(self, config: ACTAlignedHighRateConfig) -> None:
        super().__init__()
        self.config = config
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.sequence_position = SinusoidalSequencePositionEncoding(
            config.force_encoder_token_count,
            config.d_model,
        )
        self.token_type = TokenTypeEmbedding(2, config.d_model)
        self.encoder = ACTTransformerEncoder(config)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(
        self,
        interval_tokens: torch.Tensor,
        *,
        interval_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(interval_tokens, torch.Tensor):
            raise TypeError("interval_tokens must be a torch.Tensor")
        expected_suffix = (
            self.config.max_online_force_intervals,
            self.config.d_model,
        )
        if interval_tokens.ndim != 3 or tuple(interval_tokens.shape[1:]) != expected_suffix:
            raise ValueError(
                "interval_tokens must have shape "
                f"[B, {expected_suffix[0]}, {expected_suffix[1]}]"
            )
        if not interval_tokens.is_floating_point():
            raise ValueError("interval_tokens must be floating point")
        require_padding_mask(
            interval_padding_mask,
            name="interval_padding_mask",
            batch_size=interval_tokens.shape[0],
            sequence_length=self.config.max_online_force_intervals,
        )
        if interval_padding_mask.device != interval_tokens.device:
            raise ValueError("interval mask and tokens must share one device")
        if interval_padding_mask.all(dim=1).any():
            raise ValueError("each online history must contain a valid force interval")

        batch_size = interval_tokens.shape[0]
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_token, interval_tokens), dim=1)
        type_ids = torch.full(
            (self.config.force_encoder_token_count,),
            FORCE_SAMPLE_TYPE,
            dtype=torch.long,
            device=tokens.device,
        )
        type_ids[0] = FORCE_CLS_TYPE
        position = self.sequence_position(tokens) + self.token_type(type_ids).unsqueeze(0)
        cls_mask = torch.zeros(
            batch_size,
            1,
            dtype=torch.bool,
            device=tokens.device,
        )
        padding_mask = torch.cat((cls_mask, interval_padding_mask), dim=1)
        encoded = self.encoder(
            tokens,
            position=position,
            padding_mask=padding_mask,
        )
        return encoded[:, 0]


class ACTAlignedRoleOnlineForceIntervalEncoder(nn.Module):
    """Single-stack cross-time, cross-role Transformer returning three role features.

    Input: ``[B, 3, I, d_model]`` (ordered ``lateral, axial, moment``).
    Output: ``[B, 3, d_model]``.
    """

    def __init__(self, config: ACTAlignedHighRateConfig) -> None:
        super().__init__()
        self.config = config
        self.role_cls_tokens = nn.Parameter(torch.zeros(1, 3, config.d_model))
        self.interval_position = SinusoidalSequencePositionEncoding(
            config.max_online_force_intervals,
            config.d_model,
        )
        self.role_embedding = TokenTypeEmbedding(3, config.d_model)
        self.kind_embedding = TokenTypeEmbedding(2, config.d_model)
        self.encoder = ACTTransformerEncoder(config)
        nn.init.trunc_normal_(self.role_cls_tokens, std=0.02)

    def forward(
        self,
        role_interval_tokens: torch.Tensor,
        *,
        interval_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(role_interval_tokens, torch.Tensor):
            raise TypeError("role_interval_tokens must be a torch.Tensor")
        expected_suffix = (
            3,
            self.config.max_online_force_intervals,
            self.config.d_model,
        )
        if role_interval_tokens.ndim != 4 or tuple(role_interval_tokens.shape[1:]) != expected_suffix:
            raise ValueError(
                "role_interval_tokens must have shape "
                f"[B, 3, {expected_suffix[1]}, {expected_suffix[2]}]"
            )
        if not role_interval_tokens.is_floating_point():
            raise ValueError("role_interval_tokens must be floating point")
        batch_size, num_roles, interval_count, _ = role_interval_tokens.shape
        require_padding_mask(
            interval_padding_mask,
            name="interval_padding_mask",
            batch_size=batch_size,
            sequence_length=interval_count,
        )
        if interval_padding_mask.device != role_interval_tokens.device:
            raise ValueError("interval mask and tokens must share one device")
        if interval_padding_mask.all(dim=1).any():
            raise ValueError("each online history must contain a valid force interval")

        device = role_interval_tokens.device
        dtype = role_interval_tokens.dtype
        cls_tokens = self.role_cls_tokens.expand(batch_size, -1, -1).to(dtype=dtype)
        flat_intervals = role_interval_tokens.reshape(batch_size, num_roles * interval_count, self.config.d_model)
        tokens = torch.cat((cls_tokens, flat_intervals), dim=1)

        cls_role_ids = torch.arange(num_roles, dtype=torch.long, device=device)
        cls_kind_ids = torch.full((num_roles,), FORCE_CLS_TYPE, dtype=torch.long, device=device)
        cls_pos = (self.role_embedding(cls_role_ids) + self.kind_embedding(cls_kind_ids)).unsqueeze(0).expand(batch_size, -1, -1)

        time_pos = self.interval_position(role_interval_tokens[:, 0]).repeat(1, num_roles, 1)
        interval_role_ids = cls_role_ids.repeat_interleave(interval_count)
        interval_kind_ids = torch.full((num_roles * interval_count,), FORCE_SAMPLE_TYPE, dtype=torch.long, device=device)
        interval_pos = (
            time_pos
            + self.role_embedding(interval_role_ids).unsqueeze(0)
            + self.kind_embedding(interval_kind_ids).unsqueeze(0)
        )
        position = torch.cat((cls_pos.to(dtype=dtype), interval_pos.to(dtype=dtype)), dim=1)

        cls_mask = torch.zeros(batch_size, num_roles, dtype=torch.bool, device=device)
        padding_mask = torch.cat((cls_mask, interval_padding_mask.repeat(1, num_roles)), dim=1)
        encoded = self.encoder(
            tokens,
            position=position,
            padding_mask=padding_mask,
        )
        return encoded[:, :num_roles]
