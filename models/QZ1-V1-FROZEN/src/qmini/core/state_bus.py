# SPDX-License-Identifier: Apache-2.0
"""Numerically safe, non-verbal projection into the brain's latent width."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .interface import BrainConfig, SensoryPacket


def sanitize_signal(value: Tensor, *, limit: float = 1.0e6) -> Tensor:
    """Map non-finite sensor values to finite sentinels and bound magnitudes."""
    return torch.nan_to_num(value, nan=0.0, posinf=limit, neginf=-limit).clamp(
        min=-limit, max=limit
    )


class SafeRMSNorm(nn.Module):
    """RMS normalization that remains finite for zero and very large vectors."""

    def __init__(self, width: int, eps: float = 1.0e-6, limit: float = 1.0e6) -> None:
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width must be a positive integer")
        if not 0.0 < eps or not 0.0 < limit:
            raise ValueError("eps and limit must be positive")
        self.width = width
        self.eps = float(eps)
        self.limit = float(limit)
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, value: Tensor) -> Tensor:
        if not isinstance(value, Tensor) or value.shape[-1] != self.width:
            raise ValueError(f"value must end in feature width {self.width}")
        if not torch.is_floating_point(value):
            raise TypeError("SafeRMSNorm accepts floating-point tensors only")
        dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        work = sanitize_signal(value.to(dtype=dtype), limit=self.limit)
        scale = work.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        scaled = work / scale
        rms = torch.sqrt(scaled.square().mean(dim=-1, keepdim=True) + self.eps)
        normalized = scaled / rms
        result = normalized * self.weight.to(dtype=dtype)
        return result.to(dtype=value.dtype)


class StateBusEncoder(nn.Module):
    """Encode observations, motor feedback, vitals and optional ALU feedback.

    No token IDs, vocabulary, tokenizer, task identity or environment API is
    accepted by this module.
    """

    def __init__(self, config: BrainConfig) -> None:
        super().__init__()
        self.config = config
        self.obs_norm = SafeRMSNorm(config.d_obs)
        self.action_norm = SafeRMSNorm(config.d_act)
        self.vitals_norm = SafeRMSNorm(config.d_vit)
        self.alu_norm = SafeRMSNorm(config.d_alu)
        self.obs_projection = nn.Linear(config.d_obs, config.d_model)
        self.action_projection = nn.Linear(config.d_act, config.d_model)
        self.vitals_projection = nn.Linear(config.d_vit, config.d_model)
        self.alu_projection = nn.Linear(config.d_alu, config.d_model)
        self.source_logits = nn.Parameter(torch.zeros(4))
        self.output_norm = SafeRMSNorm(config.d_model)

    def forward(self, packet: SensoryPacket) -> Tensor:
        if not isinstance(packet, SensoryPacket):
            raise TypeError("StateBusEncoder expects a SensoryPacket")
        obs, action, vitals = packet.obs, packet.prev_action, packet.vitals
        if not all(isinstance(x, Tensor) and x.ndim == 3 for x in (obs, action, vitals)):
            raise ValueError("obs, prev_action and vitals must have shape [batch,time,features]")
        batch_time = obs.shape[:2]
        expected = (
            (self.config.d_obs, "obs"),
            (self.config.d_act, "prev_action"),
            (self.config.d_vit, "vitals"),
        )
        for tensor, (width, name) in zip((obs, action, vitals), expected):
            if tensor.shape[:2] != batch_time or tensor.shape[-1] != width:
                raise ValueError(f"{name} must have shape [B,T,{width}]")
            if not torch.is_floating_point(tensor):
                raise TypeError(f"{name} must be floating point")
        if action.device != obs.device or vitals.device != obs.device:
            raise ValueError("all sensory streams must share a device")
        if obs.device != self.obs_projection.weight.device:
            raise ValueError("sensory streams and StateBusEncoder must share a device")

        alu = packet.alu_feedback
        if alu is None:
            alu = obs.new_zeros((*batch_time, self.config.d_alu))
        if not isinstance(alu, Tensor) or tuple(alu.shape) != (
            *batch_time, self.config.d_alu
        ):
            raise ValueError(
                f"alu_feedback must be None or have shape [B,T,{self.config.d_alu}]"
            )
        if not torch.is_floating_point(alu) or alu.device != obs.device:
            raise ValueError("alu_feedback must be floating point and share the input device")

        model_dtype = self.obs_projection.weight.dtype
        # A reset marks the first observation of a new episode. The current
        # observation and vitals remain valid, but prev_action and ALU feedback
        # are carry-over values from t-1 and must not cross that boundary.
        if packet.episode_reset is not None:
            reset = packet.episode_reset
            if tuple(reset.shape) != tuple(batch_time):
                raise ValueError("episode_reset must have shape [B,T]")
            if reset.dtype != torch.bool or reset.device != obs.device:
                raise TypeError("episode_reset must be boolean and share input device")
            keep = (~reset).unsqueeze(-1)
            action = torch.where(keep, action, torch.zeros_like(action))
            alu = torch.where(keep, alu, torch.zeros_like(alu))

        components = torch.stack(
            (
                self.obs_projection(self.obs_norm(obs).to(dtype=model_dtype)),
                self.action_projection(self.action_norm(action).to(dtype=model_dtype)),
                self.vitals_projection(self.vitals_norm(vitals).to(dtype=model_dtype)),
                self.alu_projection(self.alu_norm(alu).to(dtype=model_dtype)),
            ),
            dim=-2,
        )
        weights = torch.softmax(self.source_logits, dim=0).to(dtype=components.dtype)
        fused = (components * weights.view(1, 1, 4, 1)).sum(dim=-2)
        return self.output_norm(fused)
