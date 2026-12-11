# SPDX-License-Identifier: Apache-2.0
"""Causal point-wise top-k mixture-of-experts reference for QZ1 V2.

Routing depends only on the current token representation. No batch-level load
state, token-position lookahead, future-token features or hidden balancing
updates are used. Only experts selected for at least one token are executed.
This is a correctness reference, not a fused/accelerated MoE kernel.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TopKExpertConfig:
    model_dim: int
    hidden_dim: int
    num_experts: int = 4
    top_k: int = 2

    def __post_init__(self) -> None:
        for value, name in (
            (self.model_dim, "model_dim"),
            (self.hidden_dim, "hidden_dim"),
            (self.num_experts, "num_experts"),
            (self.top_k, "top_k"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.top_k > self.num_experts:
            raise ValueError("top_k cannot exceed num_experts")


class _SwiGLUExpert(nn.Module):
    def __init__(self, model_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(model_dim, hidden_dim, bias=False)
        self.up = nn.Linear(model_dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, model_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TopKExpertFFN(nn.Module):
    """Per-token sparse expert FFN with stable tie-breaking and diagnostics."""

    def __init__(self, config: TopKExpertConfig) -> None:
        super().__init__()
        if not isinstance(config, TopKExpertConfig):
            raise TypeError("config must be a TopKExpertConfig")
        self.config = config
        self.router = nn.Linear(config.model_dim, config.num_experts, bias=True)
        self.experts = nn.ModuleList([
            _SwiGLUExpert(config.model_dim, config.hidden_dim)
            for _ in range(config.num_experts)
        ])

    def forward(self, hidden: Tensor, *, return_aux: bool = False):
        if not isinstance(hidden, Tensor) or hidden.ndim not in (2, 3):
            raise ValueError("hidden must have shape [N,D] or [B,T,D]")
        if hidden.shape[-1] != self.config.model_dim:
            raise ValueError(f"hidden last dimension must be {self.config.model_dim}")
        if not torch.is_floating_point(hidden):
            raise TypeError("hidden must be floating point")
        if hidden.device != self.router.weight.device or hidden.dtype != self.router.weight.dtype:
            raise TypeError("hidden and model parameters must share device and dtype")
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("hidden contains NaN or Inf")
        original_shape = hidden.shape
        flat = hidden.reshape(-1, self.config.model_dim)
        logits = self.router(flat)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("router logits contain NaN or Inf")

        # Stable sorting makes equal-logit routes deterministic (lower expert ID wins).
        selected = torch.argsort(
            logits, dim=-1, descending=True, stable=True
        )[:, :self.config.top_k]
        selected_logits = logits.gather(dim=-1, index=selected)
        weights = torch.softmax(selected_logits.float(), dim=-1).to(dtype=hidden.dtype)

        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            token_rows, route_slots = torch.where(selected == expert_id)
            if token_rows.numel() == 0:
                continue
            expert_input = flat.index_select(0, token_rows)
            expert_output = expert(expert_input)
            route_weight = weights[token_rows, route_slots].unsqueeze(-1)
            contribution = expert_output * route_weight
            output = output.index_add(0, token_rows, contribution)

        result = output.reshape(original_shape)
        if not return_aux:
            return result
        counts = torch.bincount(selected.reshape(-1), minlength=self.config.num_experts)
        diagnostics = {
            "selected_experts": selected.reshape(*original_shape[:-1], self.config.top_k),
            "route_weights": weights.reshape(*original_shape[:-1], self.config.top_k),
            "expert_assignment_counts": counts,
            "active_expert_count": (counts > 0).sum(),
            "routed_assignment_count": counts.sum(),
            "active_assignment_fraction": (counts > 0).float().mean(),
        }
        return result, diagnostics


__all__ = ["TopKExpertConfig", "TopKExpertFFN"]
