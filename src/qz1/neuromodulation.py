# SPDX-License-Identifier: Apache-2.0
"""DA/ACh/NE-style global gain control for recurrent Q-Mini-LDL memory.

The module emits bounded control signals and an explicit one-step EMA state.
It does not model literal neurochemistry. Its contraction guarantee assumes
the recurrent transport between updates is orthogonal/unitary and that beta
acts on a unit-key rank-one delta projector.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class NeuromodulatorState:
    fast_error: Tensor
    slow_error: Tensor
    error_variance: Tensor


@dataclass(frozen=True, slots=True)
class NeuromodulatorOutput:
    acetylcholine: Tensor
    norepinephrine: Tensor
    dopamine: Tensor
    alpha_effective: Tensor
    beta_effective: Tensor
    plasticity_gain: Tensor
    contraction_bound: Tensor
    next_state: NeuromodulatorState


class TriNeuromodulatoryGainSystem(nn.Module):
    """Compute ACh/NE/DA control and bounded alpha/beta modulation."""

    def __init__(
        self,
        model_dim: int,
        *,
        rho_fast: float = 0.80,
        rho_slow: float = 0.98,
        kappa_ne: float = 0.50,
        kappa_da: float = 0.50,
        kappa_uncertainty: float = 1.0,
        beta_margin: float = 0.02,
        contraction_margin: float = 1e-5,
        max_plasticity_gain: float = 1.8,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if isinstance(model_dim, bool) or not isinstance(model_dim, int) or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        for value, name in (
            (rho_fast, "rho_fast"), (rho_slow, "rho_slow"),
            (kappa_ne, "kappa_ne"), (kappa_da, "kappa_da"),
            (kappa_uncertainty, "kappa_uncertainty"), (beta_margin, "beta_margin"),
            (contraction_margin, "contraction_margin"),
            (max_plasticity_gain, "max_plasticity_gain"), (eps, "eps"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite and numeric")
        if not 0.0 < rho_fast < rho_slow < 1.0:
            raise ValueError("require 0 < rho_fast < rho_slow < 1")
        if not 0.0 <= kappa_ne < 1.0 or kappa_da < 0 or kappa_uncertainty < 0:
            raise ValueError("gain coefficients are outside their valid ranges")
        if not 0.0 < beta_margin < 1.0 or not 0.0 < contraction_margin < 0.1:
            raise ValueError("beta_margin and contraction_margin must be positive and bounded")
        if max_plasticity_gain < 1.0 or eps <= 0:
            raise ValueError("max_plasticity_gain must be >= 1 and eps must be positive")

        self.model_dim = model_dim
        self.rho_fast = float(rho_fast)
        self.rho_slow = float(rho_slow)
        self.kappa_ne = float(kappa_ne)
        self.kappa_da = float(kappa_da)
        self.kappa_uncertainty = float(kappa_uncertainty)
        self.beta_margin = float(beta_margin)
        self.contraction_margin = float(contraction_margin)
        self.max_plasticity_gain = float(max_plasticity_gain)
        self.eps = float(eps)
        self.ach_head = nn.Linear(model_dim, 1)

    def initial_state(self, batch_size: int, *, device=None, dtype=torch.float32) -> NeuromodulatorState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        shape = (batch_size,)
        return NeuromodulatorState(
            fast_error=torch.zeros(shape, device=device, dtype=dtype),
            slow_error=torch.zeros(shape, device=device, dtype=dtype),
            error_variance=torch.zeros(shape, device=device, dtype=dtype),
        )

    def forward(
        self,
        context: Tensor,
        prediction_error: Tensor,
        previous_uncertainty: Tensor,
        current_uncertainty: Tensor,
        base_alpha: Tensor,
        base_beta: Tensor,
        *,
        state: Optional[NeuromodulatorState] = None,
        pinned_mask: Optional[Tensor] = None,
    ) -> NeuromodulatorOutput:
        if not isinstance(context, Tensor) or context.ndim != 2 or context.shape[-1] != self.model_dim:
            raise ValueError(f"context must have shape [batch, {self.model_dim}]")
        if not torch.is_floating_point(context) or context.device != self.ach_head.weight.device:
            raise ValueError("context must be floating point and share module device")
        batch = context.shape[0]
        for value, name in (
            (prediction_error, "prediction_error"),
            (previous_uncertainty, "previous_uncertainty"),
            (current_uncertainty, "current_uncertainty"),
        ):
            if not isinstance(value, Tensor) or tuple(value.shape) != (batch,):
                raise ValueError(f"{name} must have shape [batch]")
            if value.device != context.device or not torch.is_floating_point(value):
                raise ValueError(f"{name} must be floating point on the input device")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} contains NaN or Inf")
        if not bool((prediction_error >= 0).all()):
            raise ValueError("prediction_error must be non-negative")
        if not bool(((previous_uncertainty >= 0) & (previous_uncertainty <= 1)).all()):
            raise ValueError("previous_uncertainty must be in [0, 1]")
        if not bool(((current_uncertainty >= 0) & (current_uncertainty <= 1)).all()):
            raise ValueError("current_uncertainty must be in [0, 1]")

        if state is None:
            state = self.initial_state(batch, device=context.device, dtype=torch.float32)
        if not isinstance(state, NeuromodulatorState):
            raise TypeError("state must be a NeuromodulatorState")
        for value, name in (
            (state.fast_error, "state.fast_error"),
            (state.slow_error, "state.slow_error"),
            (state.error_variance, "state.error_variance"),
        ):
            if not isinstance(value, Tensor) or tuple(value.shape) != (batch,) or value.device != context.device:
                raise ValueError(f"{name} must have shape [batch] and share device")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains NaN or Inf")

        if base_alpha.ndim < 1 or base_alpha.shape[0] != batch:
            raise ValueError("base_alpha must have batch as its first dimension")
        if base_beta.shape != base_alpha.shape:
            raise ValueError("base_beta must have the same shape as base_alpha")
        if base_alpha.device != context.device or base_beta.device != context.device:
            raise ValueError("base alpha/beta must share the input device")
        if not (torch.is_floating_point(base_alpha) and torch.is_floating_point(base_beta)):
            raise TypeError("base alpha/beta must be floating point")
        if not bool(torch.isfinite(base_alpha).all() and torch.isfinite(base_beta).all()):
            raise ValueError("base alpha/beta must be finite")
        if not bool((state.error_variance >= 0).all()):
            raise ValueError("state.error_variance must be non-negative")
        if not bool(((base_alpha >= 0) & (base_alpha <= 1)).all()):
            raise ValueError("base_alpha must be in [0, 1]")
        if not bool(((base_beta >= 0) & (base_beta <= 2)).all()):
            raise ValueError("base_beta must be in [0, 2]")

        work_dtype = torch.float64 if context.dtype == torch.float64 else torch.float32
        error = prediction_error.to(dtype=work_dtype)
        fast = self.rho_fast * state.fast_error.to(dtype=work_dtype) + (1.0 - self.rho_fast) * error
        slow = self.rho_slow * state.slow_error.to(dtype=work_dtype) + (1.0 - self.rho_slow) * error
        variance = (
            self.rho_slow * state.error_variance.to(dtype=work_dtype)
            + (1.0 - self.rho_slow) * (error - slow).square()
        )

        normalized_context = context.to(dtype=work_dtype)
        rms = torch.rsqrt(normalized_context.square().mean(dim=-1, keepdim=True) + self.eps)
        ach = torch.sigmoid(F.linear(
            normalized_context * rms,
            self.ach_head.weight.to(dtype=work_dtype),
            self.ach_head.bias.to(dtype=work_dtype),
        )).squeeze(-1)
        ne = torch.sigmoid((fast - slow) / torch.sqrt(variance + self.eps))
        da = torch.tanh(
            self.kappa_uncertainty *
            (previous_uncertainty.to(dtype=work_dtype) - current_uncertainty.to(dtype=work_dtype))
        )

        alpha = base_alpha.to(dtype=work_dtype)
        beta = base_beta.to(dtype=work_dtype)
        if pinned_mask is None:
            pinned = torch.zeros_like(alpha, dtype=torch.bool)
        else:
            if not isinstance(pinned_mask, Tensor) or pinned_mask.shape != alpha.shape:
                raise ValueError("pinned_mask must have the same shape as base_alpha")
            if pinned_mask.dtype != torch.bool or pinned_mask.device != context.device:
                raise TypeError("pinned_mask must be boolean and share input device")
            pinned = pinned_mask

        ne_broadcast = ne.reshape((batch,) + (1,) * (alpha.ndim - 1))
        da_broadcast = da.reshape((batch,) + (1,) * (beta.ndim - 1))
        # Pinned channels ignore NE soft-reset but are still capped strictly
        # below one; alpha=1 would invalidate the contraction proof.
        work_alpha = alpha * (1.0 - self.kappa_ne * ne_broadcast)
        pin_alpha = alpha.clamp(max=1.0 - self.contraction_margin)
        alpha_eff = torch.where(pinned, pin_alpha, work_alpha).clamp(
            min=0.0, max=1.0 - self.contraction_margin
        )

        plasticity = (
            1.0 + self.kappa_da * torch.relu(da_broadcast)
            + self.kappa_ne * ne_broadcast
        ).clamp(max=self.max_plasticity_gain)
        beta_eff = (beta * plasticity).clamp(min=0.0, max=2.0 - self.beta_margin)

        contraction = alpha_eff * torch.maximum(
            torch.ones_like(beta_eff), torch.abs(1.0 - beta_eff)
        )
        if not bool((contraction < 1.0).all()):
            raise RuntimeError("neuromodulated delta recurrence lost strict contraction")

        return NeuromodulatorOutput(
            acetylcholine=ach,
            norepinephrine=ne,
            dopamine=da,
            alpha_effective=alpha_eff,
            beta_effective=beta_eff,
            plasticity_gain=plasticity,
            contraction_bound=contraction,
            next_state=NeuromodulatorState(fast, slow, variance),
        )
