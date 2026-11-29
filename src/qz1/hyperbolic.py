# SPDX-License-Identifier: Apache-2.0
"""Numerically stable dual Euclidean/Lorentz representation for Q-Mini-LDL.

Optional research module: no token-token attention and not wired into the
baseline until hierarchy-aware training objectives are available.
"""
from __future__ import annotations
import math
from typing import Tuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DualCurvatureEmbedding(nn.Module):
    """Project hidden states into Euclidean and Lorentz-hyperbolic spaces."""
    def __init__(self, input_dim: int, euclidean_dim: int, hyperbolic_dim: int,
                 *, curvature_init: float = 1.0, curvature_min: float = 1e-3,
                 curvature_max: float = 10.0, max_tangent_radius: float = 6.0,
                 eps: float = 1e-7) -> None:
        super().__init__()
        for value, name in ((input_dim, "input_dim"), (euclidean_dim, "euclidean_dim"),
                            (hyperbolic_dim, "hyperbolic_dim")):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        for value, name in ((curvature_init, "curvature_init"), (curvature_min, "curvature_min"),
                            (curvature_max, "curvature_max"), (max_tangent_radius, "max_tangent_radius"),
                            (eps, "eps")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite and numeric")
        if not 0 < curvature_min <= curvature_init <= curvature_max:
            raise ValueError("require 0 < curvature_min <= curvature_init <= curvature_max")
        if max_tangent_radius <= 0 or eps <= 0:
            raise ValueError("max_tangent_radius and eps must be positive")
        self.input_dim, self.euclidean_dim, self.hyperbolic_dim = input_dim, euclidean_dim, hyperbolic_dim
        self.curvature_min, self.curvature_max = float(curvature_min), float(curvature_max)
        self.max_tangent_radius, self.eps = float(max_tangent_radius), float(eps)
        self.euclidean_projection = nn.Linear(input_dim, euclidean_dim, bias=False)
        self.hyperbolic_projection = nn.Linear(input_dim, hyperbolic_dim, bias=False)
        ratio = (curvature_init - curvature_min) / (curvature_max - curvature_min)
        ratio = min(max(ratio, 1e-6), 1.0 - 1e-6)
        self.raw_curvature = nn.Parameter(torch.tensor(math.log(ratio / (1.0 - ratio))))

    @property
    def curvature(self) -> Tensor:
        return self.curvature_min + (self.curvature_max - self.curvature_min) * torch.sigmoid(self.raw_curvature)

    @staticmethod
    def _sinhc(z: Tensor) -> Tensor:
        z2 = z * z
        series = 1.0 + z2 / 6.0 + z2.square() / 120.0 + z2.pow(3) / 5040.0
        safe_z = torch.where(z.abs() < 1e-4, torch.ones_like(z), z)
        return torch.where(z.abs() < 1e-4, series, torch.sinh(z) / safe_z)

    def expmap_origin(self, tangent: Tensor) -> Tensor:
        if not isinstance(tangent, Tensor) or not torch.is_floating_point(tangent):
            raise TypeError("tangent must be a floating-point tensor")
        if tangent.shape[-1] != self.hyperbolic_dim:
            raise ValueError(f"tangent last dimension must be {self.hyperbolic_dim}")
        if tangent.device != self.raw_curvature.device:
            raise ValueError("tangent and module parameters must share a device")
        dtype = torch.float64 if tangent.dtype == torch.float64 else torch.float32
        v = tangent.to(dtype=dtype)
        c = self.curvature.to(device=v.device, dtype=dtype)
        radius = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        max_radius = self.max_tangent_radius / torch.sqrt(c)
        v = v * torch.clamp(max_radius / radius.clamp_min(self.eps), max=1.0)
        z = torch.sqrt(c) * torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        time = torch.cosh(z) / torch.sqrt(c)
        spatial = self._sinhc(z) * v
        return torch.cat((time, spatial), dim=-1)

    @staticmethod
    def _stable_linear(layer: nn.Linear, hidden: Tensor) -> Tensor:
        """Project in fp32 (or fp64) even under half-precision input/autocast.

        Casting parameters is differentiable and does not mutate the module's
        stored dtype. This avoids CPU/GPU Linear dtype mismatches and keeps
        the hyperbolic tangent coordinates numerically stable.
        """
        dtype = torch.float64 if hidden.dtype == torch.float64 or layer.weight.dtype == torch.float64 else torch.float32
        return F.linear(hidden.to(dtype=dtype), layer.weight.to(dtype=dtype), None)

    def forward(self, hidden: Tensor) -> Tuple[Tensor, Tensor]:
        if not isinstance(hidden, Tensor) or not torch.is_floating_point(hidden):
            raise TypeError("hidden must be a floating-point tensor")
        if hidden.shape[-1] != self.input_dim:
            raise ValueError(f"hidden last dimension must be {self.input_dim}")
        if hidden.device != self.raw_curvature.device:
            raise ValueError("hidden and module parameters must share a device")
        euclidean = self._stable_linear(self.euclidean_projection, hidden).to(dtype=hidden.dtype)
        hyperbolic_tangent = self._stable_linear(self.hyperbolic_projection, hidden)
        return euclidean, self.expmap_origin(hyperbolic_tangent)

    def lorentz_inner(self, left: Tensor, right: Tensor) -> Tensor:
        if left.shape != right.shape or left.shape[-1] != self.hyperbolic_dim + 1:
            raise ValueError("Lorentz operands must have equal shape [..., hyperbolic_dim + 1]")
        dtype = torch.float64 if left.dtype == torch.float64 or right.dtype == torch.float64 else torch.float32
        a, b = left.to(dtype=dtype), right.to(dtype=dtype)
        return -(a[..., 0] * b[..., 0]) + (a[..., 1:] * b[..., 1:]).sum(dim=-1)

    def distance(self, left: Tensor, right: Tensor) -> Tensor:
        inner = self.lorentz_inner(left, right)
        c = self.curvature.to(device=inner.device, dtype=inner.dtype)
        return torch.acosh((-c * inner).clamp_min(1.0)) / torch.sqrt(c)


def dual_semantic_score(euclidean_left: Tensor, euclidean_right: Tensor,
                        hyperbolic_distance: Tensor, *, hyperbolic_weight: float = 1.0) -> Tensor:
    if not math.isfinite(float(hyperbolic_weight)) or hyperbolic_weight < 0:
        raise ValueError("hyperbolic_weight must be finite and non-negative")
    if euclidean_left.shape != euclidean_right.shape:
        raise ValueError("Euclidean operands must have equal shape")
    scale = math.sqrt(max(1, euclidean_left.shape[-1]))
    similarity = (euclidean_left.float() * euclidean_right.float()).sum(dim=-1) / scale
    return similarity - hyperbolic_weight * hyperbolic_distance.float()
