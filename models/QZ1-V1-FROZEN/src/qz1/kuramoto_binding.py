# SPDX-License-Identifier: Apache-2.0
"""Kuramoto-style phase binding for a small working set of concepts.

This is a bounded oscillator/readout reference, not proof of symbolic
variable-binding correctness. Circular cosine gating uses the shortest phase
relationship automatically, including wraparound at 0/2*pi.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class PhaseBindingOutput:
    phases: Tensor
    natural_frequencies: Tensor
    coupling_matrix: Tensor
    synchrony: Tensor
    phase_weights: Tensor
    bound_vectors: Tensor


class KuramotoPhaseBinding(nn.Module):
    """Content-conditioned K<=8 coupled oscillators and phase-gated readout."""

    def __init__(
        self,
        model_dim: int,
        *,
        max_items: int = 8,
        omega_max: float = 2.0,
        coupling_max: float = 1.0,
        step_size: float = 0.05,
        eps: float = 1e-6,
        phase_zero_tolerance: float = 1e-7,
    ) -> None:
        super().__init__()
        if isinstance(model_dim, bool) or not isinstance(model_dim, int) or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if isinstance(max_items, bool) or not isinstance(max_items, int) or not 1 <= max_items <= 8:
            raise ValueError("max_items must be in [1, 8]")
        for value, name in (
            (omega_max, "omega_max"), (coupling_max, "coupling_max"),
            (step_size, "step_size"), (eps, "eps"),
            (phase_zero_tolerance, "phase_zero_tolerance"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite and numeric")
        if omega_max <= 0 or coupling_max < 0 or not 0 < step_size <= 0.25:
            raise ValueError("invalid frequency, coupling, or step-size bound")
        if eps <= 0 or phase_zero_tolerance < 0:
            raise ValueError("eps must be positive and phase_zero_tolerance non-negative")
        self.model_dim = model_dim
        self.max_items = max_items
        self.omega_max = float(omega_max)
        self.coupling_max = float(coupling_max)
        self.step_size = float(step_size)
        self.eps = float(eps)
        self.phase_zero_tolerance = float(phase_zero_tolerance)
        self.omega_weights = nn.Parameter(torch.randn(model_dim) / math.sqrt(model_dim))
        self.binding_weights = nn.Parameter(torch.randn(model_dim) / math.sqrt(model_dim))

    def _rms_norm(self, vectors: Tensor) -> Tensor:
        dtype = torch.float64 if vectors.dtype == torch.float64 else torch.float32
        x = vectors.to(dtype=dtype)
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, concept_vectors: Tensor, phases: Tensor) -> PhaseBindingOutput:
        if not isinstance(concept_vectors, Tensor) or concept_vectors.ndim != 3:
            raise ValueError("concept_vectors must have shape [batch, items, model_dim]")
        if concept_vectors.shape[-1] != self.model_dim:
            raise ValueError(f"concept_vectors last dimension must be {self.model_dim}")
        batch, items, _ = concept_vectors.shape
        if not 1 <= items <= self.max_items:
            raise ValueError(f"items must be in [1, {self.max_items}]")
        if not isinstance(phases, Tensor) or phases.shape != (batch, items):
            raise ValueError("phases must have shape [batch, items]")
        if not torch.is_floating_point(concept_vectors) or not torch.is_floating_point(phases):
            raise TypeError("concept_vectors and phases must be floating point")
        if concept_vectors.device != phases.device or concept_vectors.device != self.binding_weights.device:
            raise ValueError("inputs and phase-binding parameters must share a device")
        if not bool(torch.isfinite(concept_vectors).all() and torch.isfinite(phases).all()):
            raise ValueError("phase-binding inputs must be finite")

        normalized = self._rms_norm(concept_vectors)
        dtype = normalized.dtype
        omega = self.omega_max * torch.tanh(
            torch.einsum("bkd,d->bk", normalized, self.omega_weights.to(dtype=dtype))
        )
        binding = torch.tanh(torch.einsum(
            "d,bjd,bld->bjl",
            self.binding_weights.to(dtype=dtype),
            normalized,
            normalized,
        ))
        coupling = self.coupling_max * binding
        phase_work = torch.remainder(phases.to(dtype=dtype), 2.0 * math.pi)
        # phase_diff[b,j,l] = theta_l - theta_j; sine makes the coupling
        # periodic and therefore independent of angle wraparound.
        phase_diff = phase_work.unsqueeze(1) - phase_work.unsqueeze(2)
        velocity = omega + (coupling * torch.sin(phase_diff)).sum(dim=-1) / items
        next_phases = torch.remainder(
            phase_work + self.step_size * velocity, 2.0 * math.pi
        )

        # Use circular cosine directly. Values numerically indistinguishable
        # from zero are set to zero to honor the >= pi/2 decorrelation rule.
        cosine = torch.cos(
            next_phases.unsqueeze(1) - next_phases.unsqueeze(2)
        )
        positive = torch.where(
            cosine > self.phase_zero_tolerance, cosine, torch.zeros_like(cosine)
        )
        phase_weights = positive / positive.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        bound = torch.einsum("bjl,bld->bjd", phase_weights, concept_vectors.to(dtype=dtype))
        mean_cos = torch.cos(next_phases).mean(dim=-1)
        mean_sin = torch.sin(next_phases).mean(dim=-1)
        synchrony = torch.sqrt(mean_cos.square() + mean_sin.square()).clamp(0.0, 1.0)
        return PhaseBindingOutput(
            phases=next_phases,
            natural_frequencies=omega,
            coupling_matrix=coupling,
            synchrony=synchrony,
            phase_weights=phase_weights,
            bound_vectors=bound.to(dtype=concept_vectors.dtype),
        )
