# SPDX-License-Identifier: Apache-2.0
"""Standalone bounded contact-flow refinement primitive."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ContactGaugeOutput:
    state: Tensor
    momentum: Tensor
    action: Tensor
    energy_before: Tensor
    energy_after: Tensor
    damping: Tensor


class ContactGaugeRefiner(nn.Module):
    """RK4 contact flow for H(q,p,S)=0.5||p||²+0.5||q-goal||²+gamma*S.

    Damping is parameterized in the bounded interval (0, 2), keeping the
    explicit integrator stable under training rather than allowing softplus
    damping to grow without limit.

    Its equations are qdot=p, pdot=-(q-goal)-gamma*p, and
    Sdot=0.5||p||²-0.5||q-goal||²-gamma*S. The scalar potential and its
    gradient are explicit; damping remains trainable through autograd.
    """

    def __init__(
        self,
        model_dim: int,
        *,
        steps: int = 3,
        step_size: float = 0.04,
        gamma_init: float = 0.15,
    ) -> None:
        super().__init__()
        if isinstance(model_dim, bool) or not isinstance(model_dim, int) or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 32:
            raise ValueError("steps must be in [1, 32]")
        if not math.isfinite(float(step_size)) or not 0.0 < step_size <= 0.1:
            raise ValueError("step_size must be in (0, 0.1]")
        if not math.isfinite(float(gamma_init)) or not 0.0 < gamma_init < 2.0:
            raise ValueError("gamma_init must be finite and in (0, 2)")
        self.model_dim = model_dim
        self.steps = steps
        self.step_size = float(step_size)
        self.gamma_max = 2.0
        probability = float(gamma_init) / self.gamma_max
        self.gamma_raw = nn.Parameter(torch.tensor(math.log(probability / (1.0 - probability))))
        self.initial_velocity = nn.Linear(2 * model_dim, model_dim, bias=False)
        nn.init.zeros_(self.initial_velocity.weight)

    @property
    def damping(self) -> Tensor:
        return self.gamma_max * torch.sigmoid(self.gamma_raw)

    def _derivative(self, q: Tensor, p: Tensor, action: Tensor, goal: Tensor, gamma: Tensor):
        displacement = q - goal
        kinetic = 0.5 * p.square().sum(dim=-1, keepdim=True)
        potential = 0.5 * displacement.square().sum(dim=-1, keepdim=True)
        return p, -displacement - gamma * p, kinetic - potential - gamma * action

    def _energy(self, q: Tensor, p: Tensor, goal: Tensor) -> Tensor:
        return 0.5 * (p.square().sum(dim=-1) + (q - goal).square().sum(dim=-1))

    def forward(self, state: Tensor, goal: Tensor) -> ContactGaugeOutput:
        if not isinstance(state, Tensor) or state.ndim < 2 or state.shape[-1] != self.model_dim:
            raise ValueError(f"state must have shape [..., {self.model_dim}]")
        if not isinstance(goal, Tensor) or goal.shape != state.shape:
            raise ValueError("goal must have the same shape as state")
        if not torch.is_floating_point(state) or not torch.is_floating_point(goal):
            raise TypeError("state and goal must be floating point")
        if state.device != goal.device or state.device != self.gamma_raw.device:
            raise ValueError("state, goal and parameters must share a device")
        if not bool(torch.isfinite(state).all() and torch.isfinite(goal).all()):
            raise ValueError("state and goal must be finite")

        dtype = torch.float64 if state.dtype == torch.float64 else torch.float32
        q, target = state.to(dtype), goal.to(dtype)
        velocity_input = torch.cat((q, target), dim=-1)
        p = 0.1 * (target - q) + 0.01 * F.linear(
            velocity_input, self.initial_velocity.weight.to(dtype=dtype), None
        )
        action = torch.zeros((*q.shape[:-1], 1), device=q.device, dtype=dtype)
        gamma = self.damping.to(dtype=dtype)
        energy_before = self._energy(q, p, target) + gamma * action.squeeze(-1)
        h = self.step_size
        for _ in range(self.steps):
            k1q, k1p, k1s = self._derivative(q, p, action, target, gamma)
            k2q, k2p, k2s = self._derivative(
                q + 0.5*h*k1q, p + 0.5*h*k1p, action + 0.5*h*k1s, target, gamma
            )
            k3q, k3p, k3s = self._derivative(
                q + 0.5*h*k2q, p + 0.5*h*k2p, action + 0.5*h*k2s, target, gamma
            )
            k4q, k4p, k4s = self._derivative(
                q + h*k3q, p + h*k3p, action + h*k3s, target, gamma
            )
            q = q + (h / 6.0) * (k1q + 2*k2q + 2*k3q + k4q)
            p = p + (h / 6.0) * (k1p + 2*k2p + 2*k3p + k4p)
            action = action + (h / 6.0) * (k1s + 2*k2s + 2*k3s + k4s)
        contact_action = action.squeeze(-1)
        energy_after = self._energy(q, p, target) + gamma * contact_action
        return ContactGaugeOutput(
            q.to(state.dtype), p.to(state.dtype), contact_action,
            energy_before, energy_after, gamma,
        )
