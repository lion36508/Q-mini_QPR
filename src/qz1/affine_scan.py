# SPDX-License-Identifier: Apache-2.0
"""Sequential oracle and associative Hillis-Steele prefix scan for affine recurrences.

For column-vector states, one transition is x' = A @ x + b. Chronological
composition of transition left followed by transition right is:
    A_out = A_right @ A_left
    b_out = A_right @ b_left + b_right

The parallel implementation is a correctness reference with O(T log T) work
and O(log T) dependency depth. It is not a work-efficient Blelloch scan or an
optimized GPU/TPU kernel. A full Delta-memory adapter must still prove its
operator orientation, gate bounds, gradients and EOS semantics separately.
"""
from __future__ import annotations

import torch
from torch import Tensor


def _validate_affine_inputs(
    matrices: Tensor,
    biases: Tensor,
    initial_state: Tensor,
) -> tuple[int, int, int]:
    if not isinstance(matrices, Tensor) or matrices.ndim < 3:
        raise ValueError("matrices must have shape [..., time, state_dim, state_dim]")
    if not isinstance(biases, Tensor) or biases.ndim < 2:
        raise ValueError("biases must have shape [..., time, state_dim]")
    if not isinstance(initial_state, Tensor) or initial_state.ndim < 1:
        raise ValueError("initial_state must have shape [..., state_dim]")
    if not torch.is_floating_point(matrices) or not torch.is_floating_point(biases) or not torch.is_floating_point(initial_state):
        raise TypeError("affine matrices, biases and initial_state must be floating point")

    time, state_dim = matrices.shape[-3], matrices.shape[-1]
    if matrices.shape[-2] != state_dim:
        raise ValueError("each affine matrix must be square")
    if tuple(biases.shape) != tuple(matrices.shape[:-1]):
        raise ValueError("biases must have shape [..., time, state_dim] matching matrices")
    if tuple(initial_state.shape) != tuple(matrices.shape[:-3]) + (state_dim,):
        raise ValueError("initial_state batch dimensions and state_dim must match matrices")
    if matrices.device != biases.device or matrices.device != initial_state.device:
        raise ValueError("all affine inputs must share a device")
    if matrices.dtype != biases.dtype or matrices.dtype != initial_state.dtype:
        raise TypeError("all affine inputs must share one dtype")
    if not bool(torch.isfinite(matrices).all()):
        raise ValueError("matrices contains NaN or Inf")
    if not bool(torch.isfinite(biases).all()):
        raise ValueError("biases contains NaN or Inf")
    if not bool(torch.isfinite(initial_state).all()):
        raise ValueError("initial_state contains NaN or Inf")
    return time, state_dim, matrices.ndim


def compose_affine(
    left_matrix: Tensor,
    left_bias: Tensor,
    right_matrix: Tensor,
    right_bias: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compose chronological transitions: apply left first, then right."""
    if left_matrix.ndim < 2 or right_matrix.ndim < 2:
        raise ValueError("affine matrices must have at least two dimensions")
    if left_matrix.shape[-1] != left_matrix.shape[-2] or right_matrix.shape[-1] != right_matrix.shape[-2]:
        raise ValueError("affine matrices must be square")
    dimension = left_matrix.shape[-1]
    if right_matrix.shape[-1] != dimension:
        raise ValueError("affine matrix dimensions must match")
    if left_bias.shape[-1] != dimension or right_bias.shape[-1] != dimension:
        raise ValueError("affine bias dimensions must match their matrix")
    if left_matrix.device != right_matrix.device or left_bias.device != right_bias.device:
        raise ValueError("affine operands must share a device")
    if left_matrix.dtype != right_matrix.dtype or left_bias.dtype != right_bias.dtype:
        raise TypeError("affine operands must share a dtype")

    matrix = torch.matmul(right_matrix, left_matrix)
    bias = (
        torch.matmul(right_matrix, left_bias.unsqueeze(-1)).squeeze(-1)
        + right_bias
    )
    return matrix, bias


def sequential_affine_scan(
    matrices: Tensor,
    biases: Tensor,
    initial_state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Run the chronological affine recurrence and return all post-step states.

    Returns (states, final_state) where states has shape [..., time, D].
    """
    time, _, _ = _validate_affine_inputs(matrices, biases, initial_state)
    state = initial_state
    outputs: list[Tensor] = []
    for index in range(time):
        state = (
            torch.matmul(matrices[..., index, :, :], state.unsqueeze(-1)).squeeze(-1)
            + biases[..., index, :]
        )
        outputs.append(state)
    if outputs:
        states = torch.stack(outputs, dim=-2)
    else:
        states = biases.new_empty(biases.shape)
    return states, state


def hillis_steele_affine_scan(
    matrices: Tensor,
    biases: Tensor,
    initial_state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute every affine prefix with an associative Hillis-Steele scan.

    Composition order is chronological and non-commutative. The implementation
    creates no dense history dimension beyond the supplied per-token A_t,b_t.
    It performs O(T log T) work; use only as a parallel-semantics reference
    until a work-efficient/fused backend has independent parity evidence.
    """
    time, _, _ = _validate_affine_inputs(matrices, biases, initial_state)
    if time == 0:
        return biases.new_empty(biases.shape), initial_state

    prefix_matrices = matrices
    prefix_biases = biases
    offset = 1
    while offset < time:
        left_matrices = prefix_matrices[..., :-offset, :, :]
        right_matrices = prefix_matrices[..., offset:, :, :]
        left_biases = prefix_biases[..., :-offset, :]
        right_biases = prefix_biases[..., offset:, :]

        composed_matrices = torch.matmul(right_matrices, left_matrices)
        composed_biases = (
            torch.matmul(right_matrices, left_biases.unsqueeze(-1)).squeeze(-1)
            + right_biases
        )
        prefix_matrices = torch.cat(
            (prefix_matrices[..., :offset, :, :], composed_matrices), dim=-3
        )
        prefix_biases = torch.cat(
            (prefix_biases[..., :offset, :], composed_biases), dim=-2
        )
        offset *= 2

    # [..., D] -> [..., 1, D, 1]; the singleton axis aligns with time.
    initial_column = initial_state.unsqueeze(-1).unsqueeze(-3)
    states = (
        torch.matmul(prefix_matrices, initial_column).squeeze(-1)
        + prefix_biases
    )
    final_state = states[..., -1, :]
    return states, final_state


__all__ = [
    "compose_affine",
    "sequential_affine_scan",
    "hillis_steele_affine_scan",
]
