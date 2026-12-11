# SPDX-License-Identifier: Apache-2.0
"""Exact affine representation of the QZ1 rank-one Delta-memory recurrence.

For each value row, the V1 recurrence

    S' = alpha * S * (I - beta*k*k.T) + beta*v*k.T

is represented as a column-vector affine transition

    x' = A @ x + b
    A = alpha * (I - beta*k*k.T)
    b = beta * v[row] * k

Since I - beta*k*k.T is symmetric, this is the exact transpose of the
row-state update. No alpha/beta clamps, smoothing ceiling, or approximation
are applied. EOS means "new document starts at this token": prior state is
cleared before applying the current token's write.

This adapter is a correctness path, not an optimized Delta kernel.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from .affine_scan import hillis_steele_affine_scan, sequential_affine_scan


def _validate_delta_inputs(
    keys: Tensor,
    values: Tensor,
    alphas: Tensor,
    betas: Tensor,
    initial_state: Tensor | None,
    eos_mask: Tensor | None,
    *,
    unit_norm_tolerance: float,
) -> tuple[int, int, int, Tensor]:
    if not isinstance(keys, Tensor) or keys.ndim != 3:
        raise ValueError("keys must have shape [batch, time, key_dim]")
    if not isinstance(values, Tensor) or values.ndim != 3:
        raise ValueError("values must have shape [batch, time, value_dim]")
    batch, time, key_dim = keys.shape
    if batch <= 0 or key_dim <= 0:
        raise ValueError("keys batch and key dimensions must be positive")
    if values.shape[:2] != (batch, time) or values.shape[2] <= 0:
        raise ValueError("values must have shape [batch, time, value_dim]")
    if not isinstance(alphas, Tensor) or tuple(alphas.shape) != (batch, time):
        raise ValueError("alphas must have shape [batch, time]")
    if not isinstance(betas, Tensor) or tuple(betas.shape) != (batch, time):
        raise ValueError("betas must have shape [batch, time]")
    floating = (keys, values, alphas, betas)
    if any(not torch.is_floating_point(item) for item in floating):
        raise TypeError("keys, values, alphas and betas must be floating point")
    if any(item.device != keys.device for item in floating):
        raise ValueError("all Delta inputs must share one device")
    if any(item.dtype != keys.dtype for item in floating):
        raise TypeError("all Delta inputs must share one dtype")
    if any(not bool(torch.isfinite(item).all()) for item in floating):
        raise ValueError("Delta inputs must contain only finite values")

    if bool(((alphas < 0.0) | (alphas > 1.0)).any()):
        raise ValueError("alphas must be in [0, 1]")
    if bool(((betas < 0.0) | (betas > 2.0)).any()):
        raise ValueError("betas must be in [0, 2]")
    if isinstance(unit_norm_tolerance, bool) or not isinstance(unit_norm_tolerance, (int, float)):
        raise TypeError("unit_norm_tolerance must be numeric")
    tolerance = float(unit_norm_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("unit_norm_tolerance must be finite and positive")
    if time:
        norms = torch.linalg.vector_norm(keys, dim=-1)
        if not bool(torch.isfinite(norms).all()) or not bool(torch.allclose(
            norms, torch.ones_like(norms),
            atol=float(unit_norm_tolerance), rtol=float(unit_norm_tolerance),
        )):
            raise ValueError("each key must have unit L2 norm")

    if eos_mask is not None:
        if not isinstance(eos_mask, Tensor) or tuple(eos_mask.shape) != (batch, time):
            raise ValueError("eos_mask must have shape [batch, time]")
        if eos_mask.dtype != torch.bool:
            raise TypeError("eos_mask must use bool dtype")
        if eos_mask.device != keys.device:
            raise ValueError("eos_mask and Delta inputs must share one device")

    value_dim = values.shape[2]
    expected_state = (batch, value_dim, key_dim)
    if initial_state is None:
        initial_state = keys.new_zeros(expected_state)
    elif not isinstance(initial_state, Tensor) or tuple(initial_state.shape) != expected_state:
        raise ValueError(f"initial_state must have shape {list(expected_state)}")
    elif initial_state.device != keys.device:
        raise ValueError("initial_state and Delta inputs must share one device")
    elif initial_state.dtype != keys.dtype:
        raise TypeError("initial_state and Delta inputs must share one dtype")
    elif not bool(torch.isfinite(initial_state).all()):
        raise ValueError("initial_state must contain only finite values")
    return batch, time, value_dim, initial_state


def build_delta_affine_transitions(
    keys: Tensor,
    values: Tensor,
    alphas: Tensor,
    betas: Tensor,
    *,
    eos_mask: Tensor | None = None,
    unit_norm_tolerance: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Build per-token affine transitions for a batched Delta memory.

    Args:
        keys: Unit-normalized keys [B,T,K].
        values: Values [B,T,V].
        alphas: Exact retention gates [B,T] in [0,1].
        betas: Exact write gates [B,T] in [0,2].
        eos_mask: Optional bool [B,T]. True clears old state *before* the
            current token write, so the current token remains in new state.

    Returns:
        matrices: [B,V,T,K,K], broadcast-equivalent copies of A_t.
        biases: [B,V,T,K], one additive write per value row.

    The function deliberately does not clamp alpha or beta.
    """
    batch, time, value_dim, _ = _validate_delta_inputs(
        keys, values, alphas, betas, None, eos_mask,
        unit_norm_tolerance=unit_norm_tolerance,
    )
    key_dim = keys.shape[-1]
    identity = torch.eye(key_dim, device=keys.device, dtype=keys.dtype)
    outer = keys.unsqueeze(-1) * keys.unsqueeze(-2)
    matrices = alphas[..., None, None] * (
        identity.view(1, 1, key_dim, key_dim)
        - betas[..., None, None] * outer
    )
    if eos_mask is not None:
        # Reset old-state contribution while preserving the current additive write.
        matrices = torch.where(
            eos_mask[..., None, None],
            torch.zeros_like(matrices),
            matrices,
        )
    matrices = matrices.unsqueeze(1).expand(batch, value_dim, time, key_dim, key_dim)
    biases = (
        betas[:, None, :, None]
        * values.transpose(1, 2).unsqueeze(-1)
        * keys[:, None, :, :]
    )
    return matrices, biases


def delta_affine_scan(
    keys: Tensor,
    values: Tensor,
    alphas: Tensor,
    betas: Tensor,
    initial_state: Tensor | None = None,
    *,
    eos_mask: Tensor | None = None,
    parallel: bool = True,
    unit_norm_tolerance: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Run exact Delta recurrence using the affine sequential or prefix oracle.

    Returns:
        states: [B,T,V,K], the post-write state after each token.
        final_state: [B,V,K], the final state for each batch stream.

    Set parallel=False to use the simple sequential affine oracle. The
    Hillis-Steele path is O(T log T) work and remains a reference, not a fused
    or work-efficient accelerator implementation.
    """
    if not isinstance(parallel, bool):
        raise TypeError("parallel must be a bool")
    batch, time, value_dim, state = _validate_delta_inputs(
        keys, values, alphas, betas, initial_state, eos_mask,
        unit_norm_tolerance=unit_norm_tolerance,
    )
    key_dim = keys.shape[-1]
    identity = torch.eye(key_dim, device=keys.device, dtype=keys.dtype)
    outer = keys.unsqueeze(-1) * keys.unsqueeze(-2)
    matrices = alphas[..., None, None] * (
        identity.view(1, 1, key_dim, key_dim)
        - betas[..., None, None] * outer
    )
    if eos_mask is not None:
        matrices = torch.where(
            eos_mask[..., None, None],
            torch.zeros_like(matrices),
            matrices,
        )
    matrices = matrices.unsqueeze(1).expand(batch, value_dim, time, key_dim, key_dim)
    biases = (
        betas[:, None, :, None]
        * values.transpose(1, 2).unsqueeze(-1)
        * keys[:, None, :, :]
    )
    scan = hillis_steele_affine_scan if parallel else sequential_affine_scan
    row_states, final_state = scan(matrices, biases, state)
    return row_states.permute(0, 2, 1, 3), final_state


__all__ = ["build_delta_affine_transitions", "delta_affine_scan"]
