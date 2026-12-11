# SPDX-License-Identifier: Apache-2.0
"""Structured rank-2 plane rotations for QZ1 V2 recurrent memory.

The implementation rotates each state row only in the span of two
orthonormal vectors. It never constructs a dense key_dim x key_dim matrix or
computes a matrix inverse.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
import torch.nn.functional as F


def _check_vector_pair(u: Tensor, v: Tensor, eps: float) -> None:
    if not isinstance(u, Tensor) or not isinstance(v, Tensor):
        raise TypeError("u and v must be tensors")
    if u.ndim < 1 or v.shape != u.shape:
        raise ValueError("u and v must have identical [..., key_dim] shapes")
    if u.shape[-1] < 2:
        raise ValueError("key_dim must be at least 2 for a plane rotation")
    if not (torch.is_floating_point(u) and torch.is_floating_point(v)):
        raise TypeError("u and v must be floating point")
    if u.device != v.device or u.dtype != v.dtype:
        raise ValueError("u and v must share device and dtype")
    if not (bool(torch.isfinite(u).all()) and bool(torch.isfinite(v).all())):
        raise ValueError("u and v must contain only finite values")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("eps must be numeric")
    if not math.isfinite(float(eps)) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")


def orthonormalize_plane(
    u: Tensor,
    v: Tensor,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Return deterministic orthonormal vectors spanning a stable plane.

    Degenerate u falls back to the first coordinate basis vector. If v is
    zero or nearly collinear with u, it falls back to the coordinate basis
    vector least aligned with u. The fallback is deterministic per batch row.
    """
    _check_vector_pair(u, v, eps)
    dimension = u.shape[-1]
    u_norm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    u_fallback_index = torch.zeros(u.shape[:-1], device=u.device, dtype=torch.long)
    u_fallback = F.one_hot(u_fallback_index, num_classes=dimension).to(dtype=u.dtype)
    u_hat = torch.where(
        u_norm > eps,
        u / u_norm.clamp_min(eps),
        u_fallback,
    )

    projection = (v * u_hat).sum(dim=-1, keepdim=True)
    v_orthogonal = v - projection * u_hat
    v_norm = torch.linalg.vector_norm(v_orthogonal, dim=-1, keepdim=True)

    least_aligned_index = u_hat.abs().argmin(dim=-1)
    basis = F.one_hot(least_aligned_index, num_classes=dimension).to(dtype=u.dtype)
    basis_orthogonal = basis - (basis * u_hat).sum(dim=-1, keepdim=True) * u_hat
    fallback_norm = torch.linalg.vector_norm(basis_orthogonal, dim=-1, keepdim=True)
    v_fallback = basis_orthogonal / fallback_norm.clamp_min(eps)
    v_hat = torch.where(
        v_norm > eps,
        v_orthogonal / v_norm.clamp_min(eps),
        v_fallback,
    )
    return u_hat, v_hat


def apply_rank2_plane_rotation(
    state: Tensor,
    u: Tensor,
    v: Tensor,
    theta: Tensor | float,
    *,
    eps: float = 1e-8,
) -> Tensor:
    """Rotate state rows in the (u,v) plane without a dense key-space matrix.

    Sign convention: projected coordinates transform as
        a' = cos(theta)*a - sin(theta)*b
        b' = sin(theta)*a + cos(theta)*b
    where a = row·u and b = row·v.

    state has shape [..., value_dim, key_dim]. u and v may be shared
    [key_dim] vectors or batch/stream-specific [..., key_dim] vectors.
    theta may be scalar or broadcastable to the state leading dimensions.
    """
    if not isinstance(state, Tensor) or state.ndim < 2:
        raise ValueError("state must have shape [..., value_dim, key_dim]")
    if not torch.is_floating_point(state):
        raise TypeError("state must be floating point")
    if state.shape[-1] < 2:
        raise ValueError("key_dim must be at least 2")
    if not bool(torch.isfinite(state).all()):
        raise ValueError("state must contain only finite values")
    if not isinstance(u, Tensor) or not isinstance(v, Tensor):
        raise TypeError("u and v must be tensors")
    if u.ndim < 1 or v.shape != u.shape:
        raise ValueError("u and v must have identical [..., key_dim] shapes")
    if u.shape[-1] != state.shape[-1]:
        raise ValueError("u and v last dimensions must match state key_dim")
    if u.device != state.device or v.device != state.device:
        raise ValueError("state, u and v must share a device")
    if u.dtype != state.dtype or v.dtype != state.dtype:
        raise TypeError("state, u and v must share a dtype")

    leading_shape = state.shape[:-2]
    try:
        u_b = torch.broadcast_to(u, leading_shape + (state.shape[-1],))
        v_b = torch.broadcast_to(v, leading_shape + (state.shape[-1],))
    except RuntimeError as exc:
        raise ValueError("u and v leading dimensions are not broadcastable to state") from exc

    if isinstance(theta, Tensor):
        if theta.device != state.device:
            raise ValueError("theta and state must share a device")
        if not torch.is_floating_point(theta):
            raise TypeError("theta tensor must be floating point")
        theta_b = theta.to(dtype=state.dtype)
    elif isinstance(theta, (int, float)) and not isinstance(theta, bool):
        theta_b = torch.tensor(theta, device=state.device, dtype=state.dtype)
    else:
        raise TypeError("theta must be a finite real scalar or floating tensor")
    if not bool(torch.isfinite(theta_b).all()):
        raise ValueError("theta must be finite")
    try:
        theta_b = torch.broadcast_to(theta_b, leading_shape)
    except RuntimeError as exc:
        raise ValueError("theta is not broadcastable to state leading dimensions") from exc

    u_hat, v_hat = orthonormalize_plane(u_b, v_b, eps=eps)
    projection_u = (state * u_hat.unsqueeze(-2)).sum(dim=-1)
    projection_v = (state * v_hat.unsqueeze(-2)).sum(dim=-1)
    cosine = torch.cos(theta_b).unsqueeze(-1)
    sine = torch.sin(theta_b).unsqueeze(-1)

    delta_u = (cosine - 1.0) * projection_u - sine * projection_v
    delta_v = sine * projection_u + (cosine - 1.0) * projection_v
    rotated = (
        state
        + delta_u.unsqueeze(-1) * u_hat.unsqueeze(-2)
        + delta_v.unsqueeze(-1) * v_hat.unsqueeze(-2)
    )
    if not bool(torch.isfinite(rotated).all()):
        raise FloatingPointError("plane rotation produced a non-finite state")
    return rotated


__all__ = ["orthonormalize_plane", "apply_rank2_plane_rotation"]
