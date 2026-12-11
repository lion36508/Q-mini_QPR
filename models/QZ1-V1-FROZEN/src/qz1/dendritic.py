# SPDX-License-Identifier: Apache-2.0
"""Two-compartment pyramidal-dendrite reference operator.

This is a trainable dense PyTorch reference, not a multiplier-free Q5 kernel.
The basal and apical compartments remain separate until a coincidence gate
combines bottom-up evidence with top-down context. Top-k activation uses a
straight-through mask: the forward pass is sparse while the backward path uses
the unmasked activity gradient.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _work_dtype(*tensors: Tensor) -> torch.dtype:
    return torch.float64 if any(t.dtype == torch.float64 for t in tensors) else torch.float32


def _stable_linear(layer: nn.Linear, inputs: Tensor, dtype: torch.dtype) -> Tensor:
    bias = None if layer.bias is None else layer.bias.to(dtype=dtype)
    return F.linear(inputs.to(dtype=dtype), layer.weight.to(dtype=dtype), bias)


class RMSNorm(nn.Module):
    """Small explicit RMSNorm with a learnable channel gain."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width must be a positive integer")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.width = width
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        dtype = _work_dtype(x, self.weight)
        work = x.to(dtype=dtype)
        scale = torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + self.eps)
        return (work * scale * self.weight.to(dtype=dtype)).to(dtype=x.dtype)


@dataclass(frozen=True, slots=True)
class DendriticOutput:
    output: Tensor
    basal: Tensor
    apical: Tensor
    calcium_gate: Tensor
    dense_activity: Tensor
    sparse_activity: Tensor
    active_mask: Tensor


class TwoCompartmentPyramidalDendrite(nn.Module):
    """Basal/apical coincidence operator with ReLU-squared top-k activity.

    The module accepts one bottom-up feature and one context feature per token.
    Top-k sparsity is over the hidden channel axis; no cross-token attention or
    sequence mixing is performed.
    """

    def __init__(
        self,
        input_dim: int,
        context_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        top_k: int,
        eps: float = 1e-6,
        debug_checks: bool = False,
    ) -> None:
        super().__init__()
        for value, name in (
            (input_dim, "input_dim"),
            (context_dim, "context_dim"),
            (hidden_dim, "hidden_dim"),
            (output_dim, "output_dim"),
            (top_k, "top_k"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if top_k > hidden_dim:
            raise ValueError("top_k cannot exceed hidden_dim")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        if not isinstance(debug_checks, bool):
            raise TypeError("debug_checks must be a boolean")

        self.input_dim = input_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.top_k = top_k
        self.eps = float(eps)
        self.debug_checks = debug_checks

        self.basal_projection = nn.Linear(input_dim, hidden_dim, bias=False)
        self.apical_projection = nn.Linear(context_dim, hidden_dim, bias=False)
        self.feature_up = nn.Linear(input_dim, hidden_dim, bias=False)
        self.sub_norm = RMSNorm(hidden_dim, eps)
        self.down_projection = nn.Linear(hidden_dim, output_dim, bias=False)

        self.raw_beta_ca = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.raw_calcium_gain = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.calcium_threshold = nn.Parameter(torch.zeros(hidden_dim))

    @property
    def beta_ca(self) -> Tensor:
        return F.softplus(self.raw_beta_ca).clamp_min(1e-6)

    @property
    def calcium_gain(self) -> Tensor:
        return F.softplus(self.raw_calcium_gain)

    def forward(self, bottom_up: Tensor, context: Tensor, *, return_details: bool = False):
        if not isinstance(bottom_up, Tensor) or not isinstance(context, Tensor):
            raise TypeError("bottom_up and context must be tensors")
        if bottom_up.ndim != 3 or bottom_up.shape[-1] != self.input_dim:
            raise ValueError(f"bottom_up must have shape [batch, time, {self.input_dim}]")
        if context.ndim != 3 or context.shape[:2] != bottom_up.shape[:2] or context.shape[-1] != self.context_dim:
            raise ValueError(f"context must have shape [batch, time, {self.context_dim}]")
        if not (torch.is_floating_point(bottom_up) and torch.is_floating_point(context)):
            raise TypeError("bottom_up and context must be floating point")
        if bottom_up.device != context.device or bottom_up.device != self.basal_projection.weight.device:
            raise ValueError("inputs and module parameters must share a device")

        dtype = _work_dtype(bottom_up, context, self.basal_projection.weight)
        x = bottom_up.to(dtype=dtype)
        c = context.to(dtype=dtype)
        basal = _stable_linear(self.basal_projection, x, dtype)
        apical_norm = F.normalize(c, p=2.0, dim=-1, eps=self.eps) * math.sqrt(self.context_dim)
        apical = _stable_linear(self.apical_projection, apical_norm, dtype)
        coincidence = apical * torch.tanh(basal)
        calcium = torch.sigmoid(
            self.beta_ca.to(dtype=dtype) *
            (coincidence - self.calcium_threshold.to(dtype=dtype))
        )
        dense = F.relu(basal).square() * (
            1.0 + self.calcium_gain.to(dtype=dtype) * calcium
        )

        indices = torch.topk(dense, k=self.top_k, dim=-1, largest=True, sorted=False).indices
        mask = torch.zeros_like(dense).scatter_(-1, indices, 1.0)
        sparse_forward = dense * mask
        sparse = dense + (sparse_forward - dense).detach()

        up = _stable_linear(self.feature_up, x, dtype)
        fused = self.sub_norm((sparse * up).to(dtype=bottom_up.dtype)).to(dtype=dtype)
        output = _stable_linear(self.down_projection, fused, dtype).to(dtype=bottom_up.dtype)

        if self.debug_checks:
            for name, value in (
                ("basal", basal), ("apical", apical), ("calcium", calcium),
                ("dense activity", dense), ("sparse activity", sparse), ("output", output),
            ):
                if not bool(torch.isfinite(value).all()):
                    raise FloatingPointError(f"dendritic {name} contains NaN or Inf")
            if bool((sparse < 0).any()):
                raise RuntimeError("ReLU-squared activity must be non-negative")

        if not return_details:
            return output
        return DendriticOutput(
            output=output,
            basal=basal,
            apical=apical,
            calcium_gate=calcium,
            dense_activity=dense,
            sparse_activity=sparse,
            active_mask=mask.to(dtype=torch.bool),
        )
