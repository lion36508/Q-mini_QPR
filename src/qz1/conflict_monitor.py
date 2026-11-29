# SPDX-License-Identifier: Apache-2.0
"""ACC-style dual-process conflict and second-order user-belief tracking."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class ACCConflictOutput:
    energy: Tensor
    system_disagreement: Tensor
    action_ambiguity: Tensor
    top1_margin: Tensor


class ACCConflictMonitor(nn.Module):
    """Measure disagreement between first-pass and current latent decisions."""

    def __init__(self, *, margin_slope: float = 4.0, eps: float = 1e-8) -> None:
        super().__init__()
        for value, name in ((margin_slope, "margin_slope"), (eps, "eps")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite and numeric")
        if margin_slope <= 0 or eps <= 0:
            raise ValueError("margin_slope and eps must be positive")
        self.margin_slope = float(margin_slope)
        self.eps = float(eps)

    def forward(
        self,
        first_pass_state: Tensor,
        current_state: Tensor,
        action_logits: Tensor,
    ) -> ACCConflictOutput:
        if not all(isinstance(x, Tensor) for x in (first_pass_state, current_state, action_logits)):
            raise TypeError("ACC inputs must be tensors")
        if first_pass_state.ndim != 2 or current_state.shape != first_pass_state.shape:
            raise ValueError("states must share shape [batch, model_dim]")
        if action_logits.ndim != 2 or action_logits.shape[0] != first_pass_state.shape[0] or action_logits.shape[1] < 2:
            raise ValueError("action_logits must have shape [batch, actions>=2]")
        if not all(torch.is_floating_point(x) for x in (first_pass_state, current_state, action_logits)):
            raise TypeError("ACC inputs must be floating point")
        if not (first_pass_state.device == current_state.device == action_logits.device):
            raise ValueError("ACC inputs must share a device")
        if not all(bool(torch.isfinite(x).all()) for x in (first_pass_state, current_state, action_logits)):
            raise ValueError("ACC inputs contain NaN or Inf")

        first = F.normalize(first_pass_state.float(), p=2, dim=-1, eps=self.eps)
        current = F.normalize(current_state.float(), p=2, dim=-1, eps=self.eps)
        similarity = (first * current).sum(dim=-1).clamp(-1.0, 1.0)
        disagreement = 1.0 - similarity

        top_two = torch.topk(action_logits.float(), k=2, dim=-1, largest=True, sorted=True).values
        margin = top_two[:, 0] - top_two[:, 1]
        ambiguity = torch.sigmoid(-self.margin_slope * margin)
        energy = (disagreement + ambiguity).clamp(min=0.0, max=3.0)
        return ACCConflictOutput(energy, disagreement, ambiguity, margin)


def allow_early_halt(
    *,
    uncertainty: Tensor,
    residual: Tensor,
    epistemic_budget: float,
    chaos: Tensor,
    chaos_threshold: float,
    acc_energy: Tensor,
    acc_threshold: float,
    residual_weight: float = 1.0,
    contradiction_energy: Tensor | None = None,
    contradiction_threshold: float = math.inf,
) -> Tensor:
    """Return a per-example halt mask after every independent guard passes.

    The epistemic guard matches U_epi + gamma_res * E_res <= budget.
    Lyapunov/chaos values may be negative; negative finite-time exponents are
    valid stable-dynamics observations and must not be rejected.
    """
    tensors = [uncertainty, residual, chaos, acc_energy]
    if contradiction_energy is not None:
        tensors.append(contradiction_energy)
    if not all(isinstance(x, Tensor) for x in tensors):
        raise TypeError("all halt metrics must be tensors")
    if len({x.device for x in tensors}) != 1:
        raise ValueError("all halt metrics must share a device")
    shape = uncertainty.shape
    if uncertainty.ndim != 1 or any(x.shape != shape for x in tensors):
        raise ValueError("halt metrics must share shape [batch]")
    if any(not torch.is_floating_point(x) for x in tensors):
        raise TypeError("halt metrics must be floating point")
    for value, name in (
        (epistemic_budget, "epistemic_budget"),
        (residual_weight, "residual_weight"),
        (chaos_threshold, "chaos_threshold"),
        (acc_threshold, "acc_threshold"),
        (contradiction_threshold, "contradiction_threshold"),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(float(value)):
            raise ValueError(f"{name} must be numeric and not NaN")
    if epistemic_budget < 0 or residual_weight < 0 or acc_threshold < 0 or contradiction_threshold < 0:
        raise ValueError("epistemic, residual-weight and conflict thresholds must be non-negative")
    if not all(bool(torch.isfinite(x).all()) for x in tensors):
        raise ValueError("halt metrics must be finite")
    if not bool(((uncertainty >= 0) & (uncertainty <= 1)).all()):
        raise ValueError("uncertainty must be in [0, 1]")
    if not bool((residual >= 0).all()) or not bool((acc_energy >= 0).all()):
        raise ValueError("residual and ACC conflict energy must be non-negative")
    if contradiction_energy is not None and not bool((contradiction_energy >= 0).all()):
        raise ValueError("contradiction_energy must be non-negative")

    epistemic = uncertainty + residual_weight * residual
    allow = (
        (epistemic <= epistemic_budget)
        & (chaos <= chaos_threshold)
        & (acc_energy <= acc_threshold)
    )
    if contradiction_energy is not None:
        allow = allow & (contradiction_energy <= contradiction_threshold)
    return allow


@dataclass(frozen=True, slots=True)
class UserBeliefOutput:
    belief_state: Tensor
    information_gap: Tensor
    coda_context: Tensor


class SecondOrderUserBeliefTracker(nn.Module):
    """Track the listener's believed knowledge separately from model state.

    The belief state changes only where external_input_mask is true. Silent
    latent reasoning must call update with a false mask, preserving belief
    state exactly.
    """

    def __init__(self, model_dim: int, belief_dim: int | None = None, *, alpha: float = 0.9, eps: float = 1e-6) -> None:
        super().__init__()
        if isinstance(model_dim, bool) or not isinstance(model_dim, int) or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        width = max(1, model_dim // 4) if belief_dim is None else belief_dim
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("belief_dim must be a positive integer")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.model_dim = model_dim
        self.belief_dim = width
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.user_encoder = nn.Linear(model_dim, width, bias=False)
        self.belief_decoder = nn.Linear(width, model_dim, bias=False)
        self.gap_projection = nn.Linear(model_dim, model_dim, bias=False)

    def initial_state(self, batch_size: int, *, device=None, dtype=torch.float32) -> Tensor:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        return torch.zeros(batch_size, self.belief_dim, device=device, dtype=dtype)

    def _linear(self, layer: nn.Linear, x: Tensor, dtype: torch.dtype) -> Tensor:
        return F.linear(
            x.to(dtype=dtype),
            layer.weight.to(dtype=dtype),
            None if layer.bias is None else layer.bias.to(dtype=dtype),
        )

    def update(
        self,
        previous_belief: Tensor,
        external_user_state: Tensor,
        external_input_mask: Tensor,
        model_state: Tensor,
    ) -> UserBeliefOutput:
        if not all(isinstance(x, Tensor) for x in (previous_belief, external_user_state, external_input_mask, model_state)):
            raise TypeError("all user-belief tracker inputs must be tensors")
        if previous_belief.ndim != 2 or previous_belief.shape[-1] != self.belief_dim:
            raise ValueError(f"previous_belief must have shape [batch, {self.belief_dim}]")
        if external_user_state.ndim != 2 or external_user_state.shape[-1] != self.model_dim:
            raise ValueError(f"external_user_state must have shape [batch, {self.model_dim}]")
        if model_state.shape != external_user_state.shape:
            raise ValueError("model_state must match external_user_state shape")
        batch = external_user_state.shape[0]
        if previous_belief.shape[0] != batch:
            raise ValueError("belief and user state batch sizes differ")
        if external_input_mask.shape != (batch,) or external_input_mask.dtype != torch.bool:
            raise ValueError("external_input_mask must be boolean with shape [batch]")
        devices = {previous_belief.device, external_user_state.device, model_state.device, external_input_mask.device}
        if len(devices) != 1 or external_user_state.device != self.user_encoder.weight.device:
            raise ValueError("all tracker inputs and parameters must share a device")
        if not all(torch.is_floating_point(x) for x in (previous_belief, external_user_state, model_state)):
            raise TypeError("belief and state tensors must be floating point")
        if not all(bool(torch.isfinite(x).all()) for x in (previous_belief, external_user_state, model_state)):
            raise ValueError("belief tracker inputs must be finite")

        dtype = torch.float64 if external_user_state.dtype == torch.float64 else torch.float32
        encoded = self._linear(self.user_encoder, external_user_state, dtype)
        candidate = self.alpha * previous_belief.to(dtype=dtype) + (1.0 - self.alpha) * encoded
        mask = external_input_mask.unsqueeze(-1)
        next_belief = torch.where(mask, candidate, previous_belief.to(dtype=dtype))
        decoded = self._linear(self.belief_decoder, next_belief, dtype)
        normalized_model = F.normalize(model_state.to(dtype=dtype), p=2, dim=-1, eps=self.eps)
        normalized_belief = F.normalize(decoded, p=2, dim=-1, eps=self.eps)
        gap = normalized_model - normalized_belief
        coda = model_state.to(dtype=dtype) + self._linear(self.gap_projection, gap, dtype)
        return UserBeliefOutput(next_belief, gap, coda.to(dtype=model_state.dtype))
