# SPDX-License-Identifier: Apache-2.0
"""Unified cognitive energy, executive policy and global stability checks.

The guarantees here are conditional mathematical contracts. In particular,
strict delta-memory contraction assumes the state transport is orthogonal and
the key vector is unit-normalized; this module does not certify arbitrary model
dynamics or semantic truth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cognitive import CognitiveAction


@dataclass(frozen=True, slots=True)
class CognitiveEnergyOutput:
    total: Tensor
    epistemic: Tensor
    sheaf: Tensor
    bridge: Tensor
    acc: Tensor
    positive_lyapunov: Tensor


class UnifiedCognitiveEnergy(nn.Module):
    """Compute the weighted non-negative cognitive objective."""

    def __init__(
        self,
        *,
        residual_weight: float = 1.0,
        sheaf_weight: float = 1.0,
        bridge_weight: float = 1.0,
        acc_weight: float = 1.0,
        lyapunov_weight: float = 1.0,
        uncertainty_weight: float = 1.0,
    ) -> None:
        super().__init__()
        values = (
            residual_weight, sheaf_weight, bridge_weight, acc_weight,
            lyapunov_weight, uncertainty_weight,
        )
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or x < 0 for x in values):
            raise ValueError("all cognitive-energy weights must be finite and non-negative")
        self.residual_weight = float(residual_weight)
        self.sheaf_weight = float(sheaf_weight)
        self.bridge_weight = float(bridge_weight)
        self.acc_weight = float(acc_weight)
        self.lyapunov_weight = float(lyapunov_weight)
        self.uncertainty_weight = float(uncertainty_weight)

    def forward(
        self,
        uncertainty: Tensor,
        residual: Tensor,
        sheaf_energy: Tensor,
        bridge_energy: Tensor,
        acc_energy: Tensor,
        lyapunov_exponent: Tensor,
    ) -> CognitiveEnergyOutput:
        values = (uncertainty, residual, sheaf_energy, bridge_energy, acc_energy, lyapunov_exponent)
        if not all(isinstance(x, Tensor) and torch.is_floating_point(x) for x in values):
            raise TypeError("all cognitive-energy components must be floating-point tensors")
        if len({x.device for x in values}) != 1:
            raise ValueError("all cognitive-energy components must share a device")
        if not all(bool(torch.isfinite(x).all()) for x in values):
            raise ValueError("cognitive-energy components must be finite")
        if not bool(((uncertainty >= 0) & (uncertainty <= 1)).all()):
            raise ValueError("uncertainty must be in [0, 1]")
        for value, name in (
            (residual, "residual"), (sheaf_energy, "sheaf_energy"),
            (bridge_energy, "bridge_energy"), (acc_energy, "acc_energy"),
        ):
            if not bool((value >= 0).all()):
                raise ValueError(f"{name} must be non-negative")

        positive_lyapunov = torch.relu(lyapunov_exponent)
        epistemic = self.uncertainty_weight * uncertainty + self.residual_weight * residual
        sheaf = self.sheaf_weight * sheaf_energy
        bridge = self.bridge_weight * bridge_energy
        acc = self.acc_weight * acc_energy
        positive_lyapunov = self.lyapunov_weight * positive_lyapunov
        total = epistemic + sheaf + bridge + acc + positive_lyapunov
        return CognitiveEnergyOutput(total, epistemic, sheaf, bridge, acc, positive_lyapunov)


@dataclass(frozen=True, slots=True)
class ExecutivePolicyOutput:
    logits: Tensor
    probabilities: Tensor
    actions: Tensor


class UnifiedExecutivePolicy(nn.Module):
    """THINK/CALL_ALU/EMIT policy conditioned on state and scalar guards."""

    def __init__(self, model_dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        if isinstance(model_dim, bool) or not isinstance(model_dim, int) or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.model_dim = model_dim
        self.eps = float(eps)
        self.controller = nn.Linear(model_dim + 4, len(CognitiveAction))

    def forward(
        self,
        latent_state: Tensor,
        energy: Tensor,
        sheaf_energy: Tensor,
        lyapunov_exponent: Tensor,
        acc_energy: Tensor,
    ) -> ExecutivePolicyOutput:
        if latent_state.ndim != 2 or latent_state.shape[-1] != self.model_dim:
            raise ValueError(f"latent_state must have shape [batch, {self.model_dim}]")
        batch = latent_state.shape[0]
        scalars = (energy, sheaf_energy, lyapunov_exponent, acc_energy)
        if any(not isinstance(x, Tensor) or x.shape != (batch,) for x in scalars):
            raise ValueError("each executive scalar must have shape [batch]")
        if any(x.device != latent_state.device for x in scalars):
            raise ValueError("executive inputs must share a device")
        if not torch.is_floating_point(latent_state) or any(not torch.is_floating_point(x) for x in scalars):
            raise TypeError("executive inputs must be floating point")
        if not all(bool(torch.isfinite(x).all()) for x in (latent_state, *scalars)):
            raise ValueError("executive inputs must be finite")

        dtype = torch.float64 if latent_state.dtype == torch.float64 else torch.float32
        state = latent_state.to(dtype=dtype)
        state = state * torch.rsqrt(state.square().mean(dim=-1, keepdim=True) + self.eps)
        features = torch.stack(
            (energy, sheaf_energy, lyapunov_exponent, acc_energy), dim=-1
        ).to(dtype=dtype)
        controller_input = torch.cat((state, features), dim=-1)
        logits = F.linear(
            controller_input,
            self.controller.weight.to(dtype=dtype),
            self.controller.bias.to(dtype=dtype),
        )
        probabilities = torch.softmax(logits, dim=-1)
        actions = probabilities.argmax(dim=-1)
        return ExecutivePolicyOutput(logits, probabilities, actions)


class BirkhoffResidualMixer(nn.Module):
    """Exact doubly-stochastic residual mixer from a learned permutation mixture.

    A convex mixture of permutation matrices lies in the Birkhoff polytope.
    This implementation uses the cyclic-shift permutation family plus reverse
    cyclic shifts. It is a stable restricted parameterization, not a universal
    parameterization of every doubly-stochastic matrix.
    """

    def __init__(self, streams: int, *, include_reverse: bool = True) -> None:
        super().__init__()
        if isinstance(streams, bool) or not isinstance(streams, int) or streams <= 0:
            raise ValueError("streams must be a positive integer")
        if not isinstance(include_reverse, bool):
            raise TypeError("include_reverse must be boolean")
        permutations = []
        for shift in range(streams):
            permutations.append([(index + shift) % streams for index in range(streams)])
        if include_reverse and streams > 2:
            reverse = list(reversed(range(streams)))
            for shift in range(streams):
                permutations.append([(reverse[index] + shift) % streams for index in range(streams)])
        index = torch.tensor(permutations, dtype=torch.long)
        matrices = F.one_hot(index, num_classes=streams).to(dtype=torch.float64)
        self.register_buffer("permutation_matrices", matrices)
        self.logits = nn.Parameter(torch.zeros(matrices.shape[0]))
        self.streams = streams

    def matrix(self) -> Tensor:
        weights = torch.softmax(self.logits.double(), dim=0)
        return torch.einsum("p,pij->ij", weights, self.permutation_matrices)

    def forward(self, streams: Tensor) -> Tensor:
        if not isinstance(streams, Tensor) or streams.ndim < 2 or streams.shape[-2] != self.streams:
            raise ValueError(f"streams must have shape [..., {self.streams}, features]")
        if not torch.is_floating_point(streams):
            raise TypeError("streams must be floating point")
        if streams.device != self.logits.device:
            raise ValueError("streams and mixer parameters must share a device")
        matrix = self.matrix().to(dtype=streams.dtype)
        return torch.einsum("ij,...jd->...id", matrix, streams)


@dataclass(frozen=True, slots=True)
class ContractionReport:
    maximum_bound: Tensor
    strictly_contractive: bool


def delta_contraction_report(alpha_effective: Tensor, beta_effective: Tensor) -> ContractionReport:
    """Check ||alpha * (I - beta*k*k^T)|| <= alpha for unit keys, beta in [0,2]."""
    if not isinstance(alpha_effective, Tensor) or not isinstance(beta_effective, Tensor):
        raise TypeError("alpha_effective and beta_effective must be tensors")
    if alpha_effective.device != beta_effective.device:
        raise ValueError("alpha_effective and beta_effective must share a device")
    if alpha_effective.shape != beta_effective.shape:
        raise ValueError("alpha_effective and beta_effective must have equal shapes")
    if not torch.is_floating_point(alpha_effective) or not torch.is_floating_point(beta_effective):
        raise TypeError("alpha and beta must be floating point")
    if not bool(torch.isfinite(alpha_effective).all() and torch.isfinite(beta_effective).all()):
        raise ValueError("alpha and beta must be finite")
    if not bool(((alpha_effective >= 0) & (alpha_effective < 1)).all()):
        raise ValueError("alpha_effective must be in [0, 1)")
    if not bool(((beta_effective >= 0) & (beta_effective <= 2)).all()):
        raise ValueError("beta_effective must be in [0, 2]")
    bound = alpha_effective * torch.maximum(
        torch.ones_like(beta_effective), torch.abs(1.0 - beta_effective)
    )
    return ContractionReport(bound.max(), bool((bound < 1.0).all()))


@dataclass(frozen=True, slots=True)
class PortHamiltonianRate:
    energy_rate: Tensor
    supply_rate: Tensor
    dissipation_rate: Tensor


def port_hamiltonian_energy_rate(
    grad_hamiltonian: Tensor,
    dissipation_matrix: Tensor,
    port_matrix: Tensor,
    port_input: Tensor,
    *,
    psd_tolerance: float = 1e-6,
) -> PortHamiltonianRate:
    """Evaluate dH = -grad(H)^T R grad(H) + grad(H)^T B e.

    The supplied R must be symmetric positive semidefinite. A numerical
    eigenvalue check is performed because the dissipation inequality depends
    on this condition.
    """
    if grad_hamiltonian.ndim < 1:
        raise ValueError("grad_hamiltonian must have a state dimension")
    n = grad_hamiltonian.shape[-1]
    if dissipation_matrix.shape != (n, n):
        raise ValueError("dissipation_matrix must have shape [state_dim, state_dim]")
    if port_matrix.ndim != 2 or port_matrix.shape[0] != n:
        raise ValueError("port_matrix must have shape [state_dim, port_dim]")
    if port_input.shape != (*grad_hamiltonian.shape[:-1], port_matrix.shape[1]):
        raise ValueError("port_input shape must match grad_hamiltonian leading dimensions and port_dim")
    tensors = (grad_hamiltonian, dissipation_matrix, port_matrix, port_input)
    if not all(torch.is_floating_point(x) for x in tensors):
        raise TypeError("port-Hamiltonian inputs must be floating point")
    if len({x.device for x in tensors}) != 1:
        raise ValueError("port-Hamiltonian inputs must share a device")
    if not all(bool(torch.isfinite(x).all()) for x in tensors):
        raise ValueError("port-Hamiltonian inputs must be finite")
    if isinstance(psd_tolerance, bool) or not isinstance(psd_tolerance, (int, float)) or not math.isfinite(float(psd_tolerance)) or psd_tolerance < 0:
        raise ValueError("psd_tolerance must be finite and non-negative")
    dtype = torch.float64 if any(x.dtype == torch.float64 for x in tensors) else torch.float32
    r = dissipation_matrix.to(dtype=dtype)
    if not torch.allclose(r, r.T, atol=psd_tolerance, rtol=0.0):
        raise ValueError("dissipation_matrix must be symmetric")
    eigenvalues = torch.linalg.eigvalsh(r)
    if bool((eigenvalues < -psd_tolerance).any()):
        raise ValueError("dissipation_matrix must be positive semidefinite")
    grad = grad_hamiltonian.to(dtype=dtype)
    b = port_matrix.to(dtype=dtype)
    e = port_input.to(dtype=dtype)
    dissipative = torch.einsum("...i,ij,...j->...", grad, r, grad)
    supply = (grad * torch.matmul(e, b.T)).sum(dim=-1)
    rate = -dissipative + supply
    if bool((rate > supply + psd_tolerance).any()):
        raise RuntimeError("Port-Hamiltonian dissipation inequality was violated")
    return PortHamiltonianRate(rate, supply, dissipative)
