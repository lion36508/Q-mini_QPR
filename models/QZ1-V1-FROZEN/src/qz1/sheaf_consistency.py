# SPDX-License-Identifier: Apache-2.0
"""Cellular-sheaf consistency energy and contractive diffusion reference.

The graph is undirected. Each edge has one restriction map from each endpoint
to a common edge stalk. Maps are constrained by Frobenius norm <= 1, which
also bounds their spectral norm. Diffusion freezes edge weights during one
diffusion call so the stated quadratic-energy decrease applies to a fixed PSD
Laplacian.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class SheafConsistencyOutput:
    energy: Tensor
    laplacian_action: Tensor
    edge_residuals: Tensor
    edge_weights: Tensor
    maximum_weighted_degree: Tensor
    maximum_step_size: Tensor


@dataclass(frozen=True, slots=True)
class SheafDiffusionOutput:
    states: Tensor
    energy_history: Tensor
    edge_weights: Tensor
    step_size: float


class CellularSheafConsistency(nn.Module):
    """Small-K cellular sheaf Laplacian for active facts/concepts.

    Args:
        num_nodes: Number of active concept/fact slots.
        state_dim: Dimension of each node stalk.
        edge_dim: Dimension of each edge stalk.
        edges: Undirected endpoint pairs, shape [num_edges, 2].
        eps: Numerical floor for RMS normalization.

    Input state shape is [batch, num_nodes, state_dim].
    """

    def __init__(
        self,
        num_nodes: int,
        state_dim: int,
        edge_dim: int,
        edges: Sequence[Sequence[int]],
        *,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        for value, name in ((num_nodes, "num_nodes"), (state_dim, "state_dim"), (edge_dim, "edge_dim")):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if num_nodes > 8:
            raise ValueError("the active sheaf graph is bounded to at most 8 nodes")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        edge_tensor = torch.as_tensor(edges, dtype=torch.long)
        if edge_tensor.ndim != 2 or edge_tensor.shape[1] != 2 or edge_tensor.shape[0] == 0:
            raise ValueError("edges must be a non-empty sequence with shape [num_edges, 2]")
        if bool((edge_tensor < 0).any()) or bool((edge_tensor >= num_nodes).any()):
            raise ValueError("edge endpoint is outside [0, num_nodes)")
        if bool((edge_tensor[:, 0] == edge_tensor[:, 1]).any()):
            raise ValueError("self-edges are not supported")
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.edge_dim = edge_dim
        self.eps = float(eps)
        self.register_buffer("edges", edge_tensor)
        edge_count = edge_tensor.shape[0]
        self.raw_restrictions = nn.Parameter(
            torch.randn(edge_count, 2, edge_dim, state_dim) / math.sqrt(state_dim)
        )

    def restriction_maps(self) -> Tensor:
        """Return incidence maps with Frobenius and spectral norms <= 1."""
        raw = self.raw_restrictions
        norm = torch.linalg.matrix_norm(raw, ord="fro", dim=(-2, -1), keepdim=True)
        return raw / norm.clamp_min(1.0)

    def _validate_states(self, states: Tensor) -> None:
        if not isinstance(states, Tensor) or states.ndim != 3:
            raise ValueError("states must have shape [batch, num_nodes, state_dim]")
        if tuple(states.shape[1:]) != (self.num_nodes, self.state_dim):
            raise ValueError(
                f"states must have shape [batch, {self.num_nodes}, {self.state_dim}]"
            )
        if not torch.is_floating_point(states):
            raise TypeError("states must be floating point")
        if states.device != self.raw_restrictions.device:
            raise ValueError("states and sheaf parameters must share a device")
        if not bool(torch.isfinite(states).all()):
            raise ValueError("states contain NaN or Inf")

    def _edge_weights(self, states: Tensor) -> Tensor:
        work = states.float() if states.dtype in (torch.float16, torch.bfloat16) else states
        rms = work * torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + self.eps)
        left = rms[:, self.edges[:, 0], :]
        right = rms[:, self.edges[:, 1], :]
        similarity = (left * right).sum(dim=-1) / math.sqrt(self.state_dim)
        return torch.sigmoid(similarity)

    def _validate_edge_weights(self, weights: Tensor, batch: int) -> Tensor:
        expected = (batch, self.edges.shape[0])
        if not isinstance(weights, Tensor) or tuple(weights.shape) != expected:
            raise ValueError(f"edge_weights must have shape {expected}")
        if weights.device != self.raw_restrictions.device or not torch.is_floating_point(weights):
            raise ValueError("edge_weights must be floating point and share the sheaf device")
        if not bool(torch.isfinite(weights).all()) or not bool((weights >= 0).all()):
            raise ValueError("edge_weights must be finite and non-negative")
        return weights

    def _degree(self, weights: Tensor) -> tuple[Tensor, Tensor]:
        batch = weights.shape[0]
        degree = weights.new_zeros((batch, self.num_nodes))
        degree = degree.index_add(1, self.edges[:, 0], weights)
        degree = degree.index_add(1, self.edges[:, 1], weights)
        maximum = degree.max()
        eta_max = 1.0 / (2.0 * maximum.clamp_min(self.eps))
        return maximum, eta_max

    def _compute_with_fixed_maps(
        self,
        states: Tensor,
        weights: Tensor,
        maps: Tensor,
    ) -> SheafConsistencyOutput:
        left_states = states[:, self.edges[:, 0], :]
        right_states = states[:, self.edges[:, 1], :]
        left_maps, right_maps = maps[:, 0], maps[:, 1]
        work_dtype = torch.float64 if states.dtype == torch.float64 else torch.float32
        left = torch.einsum(
            "bed,ecd->bec", left_states.to(work_dtype), left_maps.to(work_dtype)
        )
        right = torch.einsum(
            "bed,ecd->bec", right_states.to(work_dtype), right_maps.to(work_dtype)
        )
        difference = left - right
        w = weights.to(dtype=work_dtype)
        energy = 0.5 * (w.unsqueeze(-1) * difference.square()).sum(dim=(-1, -2))

        grad_left = torch.einsum(
            "be,bec,ecd->bed", w, difference, left_maps.to(work_dtype)
        )
        grad_right = -torch.einsum(
            "be,bec,ecd->bed", w, difference, right_maps.to(work_dtype)
        )
        laplacian = torch.zeros_like(states, dtype=work_dtype)
        laplacian = laplacian.index_add(1, self.edges[:, 0], grad_left)
        laplacian = laplacian.index_add(1, self.edges[:, 1], grad_right)
        maximum_degree, eta_max = self._degree(weights)
        residuals = difference * torch.sqrt(w.clamp_min(0)).unsqueeze(-1)
        return SheafConsistencyOutput(
            energy=energy,
            laplacian_action=laplacian.to(dtype=states.dtype),
            edge_residuals=residuals.to(dtype=states.dtype),
            edge_weights=weights,
            maximum_weighted_degree=maximum_degree,
            maximum_step_size=eta_max,
        )

    def forward(
        self,
        states: Tensor,
        *,
        edge_weights: Tensor | None = None,
    ) -> SheafConsistencyOutput:
        self._validate_states(states)
        if edge_weights is None:
            # Stop-gradient for state-derived graph weights keeps this exact
            # quadratic energy-gradient pair well-defined for the current pass.
            weights = self._edge_weights(states).detach()
        else:
            # Explicit externally supplied connections (e.g. oscillator phase
            # gates) remain differentiable, but are fixed for this evaluation.
            weights = self._validate_edge_weights(edge_weights, states.shape[0])
        return self._compute_with_fixed_maps(states, weights, self.restriction_maps())

    def diffuse(
        self,
        states: Tensor,
        *,
        steps: int = 3,
        step_size: float | None = None,
        edge_weights: Tensor | None = None,
    ) -> SheafDiffusionOutput:
        """Run fixed-Laplacian sheaf diffusion with a conservative step bound."""
        self._validate_states(states)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a non-negative integer")
        maps = self.restriction_maps()
        # Freeze edge-weight values and restriction maps over this diffusion
        # segment. Caller-supplied phase gates may retain gradients, but their
        # values are not recomputed as the state is diffused.
        weights = (
            self._edge_weights(states).detach()
            if edge_weights is None
            else self._validate_edge_weights(edge_weights, states.shape[0])
        )
        initial = self._compute_with_fixed_maps(states, weights, maps)
        safe_max = float(initial.maximum_step_size.detach())
        eta = safe_max if step_size is None else float(step_size)
        if not math.isfinite(eta) or eta <= 0:
            raise ValueError("step_size must be finite and positive")
        if eta > safe_max + 1e-12:
            raise ValueError("step_size exceeds 1 / (2 * maximum weighted degree)")

        current = states
        history = [initial.energy]
        for _ in range(steps):
            metrics = self._compute_with_fixed_maps(current, weights, maps)
            current = current - eta * metrics.laplacian_action
            updated = self._compute_with_fixed_maps(current, weights, maps)
            if bool((updated.energy > history[-1] + 1e-6).any()):
                raise RuntimeError("sheaf diffusion failed to decrease fixed-Laplacian energy")
            history.append(updated.energy)
        return SheafDiffusionOutput(
            states=current,
            energy_history=torch.stack(history, dim=0),
            edge_weights=weights,
            step_size=eta,
        )
