# SPDX-License-Identifier: Apache-2.0
"""Bidirectional means-ends latent planning and finite Neumann successor model."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class BidirectionalPlanOutput:
    forward_state: Tensor
    backward_state: Tensor
    plan_state: Tensor
    bridge_energy: Tensor


@dataclass(frozen=True, slots=True)
class SuccessorRepresentationOutput:
    matrix: Tensor
    value: Tensor
    truncation_bound: float


class BidirectionalMeansEndsPlanner(nn.Module):
    """Run bounded forward and backward latent trajectories toward a bridge."""

    def __init__(
        self,
        model_dim: int,
        *,
        latent_steps: int = 3,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if isinstance(model_dim, bool) or not isinstance(model_dim, int) or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if isinstance(latent_steps, bool) or not isinstance(latent_steps, int) or latent_steps <= 0:
            raise ValueError("latent_steps must be a positive integer")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.model_dim = model_dim
        self.latent_steps = latent_steps
        self.eps = float(eps)
        width = 2 * model_dim
        self.goal_projection = nn.Linear(model_dim, model_dim, bias=False)
        self.forward_transition = nn.Linear(width, model_dim)
        self.backward_transition = nn.Linear(width, model_dim)
        self.forward_gate = nn.Linear(width, model_dim)
        self.backward_gate = nn.Linear(width, model_dim)
        self.bridge_projection = nn.Linear(model_dim, model_dim, bias=False)

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, current_state: Tensor) -> BidirectionalPlanOutput:
        if not isinstance(current_state, Tensor) or current_state.ndim != 2 or current_state.shape[-1] != self.model_dim:
            raise ValueError(f"current_state must have shape [batch, {self.model_dim}]")
        if not torch.is_floating_point(current_state):
            raise TypeError("current_state must be floating point")
        if current_state.device != self.goal_projection.weight.device:
            raise ValueError("current_state and planner parameters must share a device")
        if not bool(torch.isfinite(current_state).all()):
            raise ValueError("current_state contains NaN or Inf")
        current = current_state
        work_dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
        current_work = current.to(dtype=work_dtype)
        forward = current_work
        backward = F.linear(
            self._norm(current_work),
            self.goal_projection.weight.to(dtype=work_dtype),
            None,
        )
        for _ in range(self.latent_steps):
            forward_input = torch.cat((forward, current_work), dim=-1)
            forward_proposal = torch.tanh(F.linear(
                forward_input,
                self.forward_transition.weight.to(dtype=work_dtype),
                self.forward_transition.bias.to(dtype=work_dtype),
            ))
            forward_rate = torch.sigmoid(F.linear(
                forward_input,
                self.forward_gate.weight.to(dtype=work_dtype),
                self.forward_gate.bias.to(dtype=work_dtype),
            ))
            forward = (1.0 - forward_rate) * forward + forward_rate * forward_proposal

            backward_input = torch.cat((backward, current_work), dim=-1)
            backward_proposal = torch.tanh(F.linear(
                backward_input,
                self.backward_transition.weight.to(dtype=work_dtype),
                self.backward_transition.bias.to(dtype=work_dtype),
            ))
            backward_rate = torch.sigmoid(F.linear(
                backward_input,
                self.backward_gate.weight.to(dtype=work_dtype),
                self.backward_gate.bias.to(dtype=work_dtype),
            ))
            backward = (1.0 - backward_rate) * backward + backward_rate * backward_proposal

        forward_norm, backward_norm = self._norm(forward), self._norm(backward)
        bridge_energy = (forward_norm - backward_norm).square().sum(dim=-1)
        bridge = F.linear(
            backward - forward,
            self.bridge_projection.weight.to(dtype=work_dtype),
            None,
        )
        plan = 0.5 * (forward + backward) + bridge
        return BidirectionalPlanOutput(
            forward_state=forward.to(dtype=current_state.dtype),
            backward_state=backward.to(dtype=current_state.dtype),
            plan_state=plan.to(dtype=current_state.dtype),
            bridge_energy=bridge_energy,
        )


def finite_neumann_successor(
    transition: Tensor,
    rewards: Tensor,
    *,
    discount: float = 0.9,
    steps: int = 3,
    row_sum_tolerance: float = 1e-5,
) -> SuccessorRepresentationOutput:
    """Compute M_N = I + gamma*T + ... + gamma^N*T^N for a small Markov graph.

    Transition must be row-stochastic. The infinity-norm truncation bound for
    the omitted tail is gamma^(N+1)/(1-gamma), because ||T||_inf = 1.
    """
    if not isinstance(transition, Tensor) or transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
        raise ValueError("transition must be a square matrix")
    states = transition.shape[0]
    if not 1 <= states <= 16:
        raise ValueError("successor representation is bounded to 1..16 sub-goals")
    if not isinstance(rewards, Tensor) or rewards.shape[-1:] != (states,):
        raise ValueError("rewards must have last dimension equal to the transition size")
    if not torch.is_floating_point(transition) or not torch.is_floating_point(rewards):
        raise TypeError("transition and rewards must be floating point")
    if transition.device != rewards.device:
        raise ValueError("transition and rewards must share a device")
    if not bool(torch.isfinite(transition).all() and torch.isfinite(rewards).all()):
        raise ValueError("transition and rewards must be finite")
    if not bool((transition >= 0).all()):
        raise ValueError("transition probabilities must be non-negative")
    row_sums = transition.sum(dim=-1)
    if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=row_sum_tolerance, rtol=0.0):
        raise ValueError("transition must be row-stochastic")
    if isinstance(discount, bool) or not isinstance(discount, (int, float)) or not math.isfinite(float(discount)) or not 0.0 < discount < 1.0:
        raise ValueError("discount must be in (0, 1)")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    if isinstance(row_sum_tolerance, bool) or not isinstance(row_sum_tolerance, (int, float)) or not math.isfinite(float(row_sum_tolerance)) or row_sum_tolerance < 0:
        raise ValueError("row_sum_tolerance must be finite and non-negative")

    dtype = torch.float64 if transition.dtype == torch.float64 or rewards.dtype == torch.float64 else torch.float32
    matrix_t = transition.to(dtype=dtype)
    reward_t = rewards.to(dtype=dtype)
    identity = torch.eye(states, device=transition.device, dtype=dtype)
    successor = identity
    for _ in range(steps):
        successor = identity + float(discount) * matrix_t @ successor
    value = torch.matmul(successor, reward_t.unsqueeze(-1)).squeeze(-1)
    bound = float(discount) ** (steps + 1) / (1.0 - float(discount))
    return SuccessorRepresentationOutput(successor, value, bound)
