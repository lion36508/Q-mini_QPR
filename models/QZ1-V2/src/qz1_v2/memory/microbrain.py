# SPDX-License-Identifier: Apache-2.0
"""Rank-16 bounded fast-weight microbrain for QZ1 V2.

This is an optional local-adaptation branch, not a symbolic theorem engine.
A pure read/forward call never mutates caller-owned state. Learning is explicit
through observe(), which applies a bounded local outer-product update to a
per-stream rank-16 fast readout.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MicrobrainConfig:
    input_dim: int
    output_dim: int
    rank: int = 16
    learning_rate: float = 0.01
    max_fast_norm: float = 4.0
    eps: float = 1e-6

    def __post_init__(self) -> None:
        for value, name in (
            (self.input_dim, "input_dim"),
            (self.output_dim, "output_dim"),
            (self.rank, "rank"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.rank != 16:
            raise ValueError("rank is fixed at 16 for this microbrain")
        for value, name in (
            (self.learning_rate, "learning_rate"),
            (self.max_fast_norm, "max_fast_norm"),
            (self.eps, "eps"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0.0 or self.max_fast_norm <= 0.0 or self.eps <= 0.0:
            raise ValueError("learning_rate, max_fast_norm and eps must be positive")


@dataclass(frozen=True)
class MicrobrainState:
    fast_weights: Tensor

    def detach(self) -> "MicrobrainState":
        return MicrobrainState(self.fast_weights.detach())

    def to(
        self,
        device: torch.device | str,
        dtype: Optional[torch.dtype] = None,
    ) -> "MicrobrainState":
        actual_dtype = self.fast_weights.dtype if dtype is None else dtype
        return MicrobrainState(self.fast_weights.to(device=device, dtype=actual_dtype))


class Rank16FastWeightMicrobrain(nn.Module):
    """Two-layer nonlinear feature path with bounded per-stream fast readout."""

    def __init__(self, config: MicrobrainConfig) -> None:
        super().__init__()
        if not isinstance(config, MicrobrainConfig):
            raise TypeError("config must be a MicrobrainConfig")
        self.config = config
        self.input_projection = nn.Linear(config.input_dim, config.rank)
        self.output_projection = nn.Linear(config.rank, config.output_dim)
        self.rank = config.rank

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: Optional[torch.dtype] = None,
    ) -> MicrobrainState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        actual_dtype = self.input_projection.weight.dtype if dtype is None else dtype
        if actual_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("state dtype must be floating point")
        weights = torch.zeros(
            batch_size, self.config.rank, self.config.output_dim,
            device=device, dtype=actual_dtype,
        )
        return MicrobrainState(weights)

    def _validate_inputs(
        self,
        inputs: Tensor,
        state: MicrobrainState,
    ) -> tuple[int, Tensor]:
        if not isinstance(inputs, Tensor) or inputs.ndim != 2:
            raise ValueError("inputs must have shape [batch, input_dim]")
        if tuple(inputs.shape[1:]) != (self.config.input_dim,):
            raise ValueError(f"inputs last dimension must be {self.config.input_dim}")
        if not torch.is_floating_point(inputs):
            raise TypeError("inputs must be floating point")
        if inputs.device != self.input_projection.weight.device:
            raise ValueError("inputs and module parameters must share a device")
        if inputs.dtype != self.input_projection.weight.dtype:
            raise TypeError("inputs and module parameters must share one dtype")
        if not bool(torch.isfinite(inputs).all()):
            raise ValueError("inputs contain NaN or Inf")
        if not isinstance(state, MicrobrainState) or not isinstance(state.fast_weights, Tensor):
            raise TypeError("state must be a MicrobrainState with tensor fast_weights")
        expected = (inputs.shape[0], self.config.rank, self.config.output_dim)
        if tuple(state.fast_weights.shape) != expected:
            raise ValueError(f"state.fast_weights must have shape {expected}")
        if state.fast_weights.device != inputs.device:
            raise ValueError("state and inputs must share a device")
        if state.fast_weights.dtype != inputs.dtype:
            raise TypeError("state and inputs must share one dtype")
        if not bool(torch.isfinite(state.fast_weights).all()):
            raise ValueError("state.fast_weights contain NaN or Inf")
        return inputs.shape[0], inputs

    def features(self, inputs: Tensor) -> Tensor:
        """Compute the slow nonlinear hidden representation."""
        if not isinstance(inputs, Tensor) or inputs.ndim != 2:
            raise ValueError("inputs must have shape [batch, input_dim]")
        if tuple(inputs.shape[1:]) != (self.config.input_dim,):
            raise ValueError(f"inputs last dimension must be {self.config.input_dim}")
        return torch.tanh(self.input_projection(inputs))

    def forward(
        self,
        inputs: Tensor,
        state: MicrobrainState,
    ) -> Tensor:
        """Pure read: returns a prediction and does not mutate fast state."""
        _, inputs = self._validate_inputs(inputs, state)
        latent = self.features(inputs)
        slow = self.output_projection(latent)
        fast = torch.bmm(latent.unsqueeze(1), state.fast_weights).squeeze(1)
        return slow + fast

    def observe(
        self,
        inputs: Tensor,
        target: Tensor,
        state: MicrobrainState,
        *,
        learning_rate: Optional[float] = None,
    ) -> tuple[Tensor, MicrobrainState, dict[str, Tensor]]:
        """Make an explicit local fast-weight update from a verified target.

        Update rule:
            B' = B + lr * h^T (target - prediction)
        where h is the rank-16 tanh feature vector. The update is performed
        per stream, then each stream's Frobenius norm is clipped to
        config.max_fast_norm. Slow parameters are not changed by observe().
        """
        batch, inputs = self._validate_inputs(inputs, state)
        if not isinstance(target, Tensor) or tuple(target.shape) != (batch, self.config.output_dim):
            raise ValueError(f"target must have shape [batch, {self.config.output_dim}]")
        if target.device != inputs.device or target.dtype != inputs.dtype:
            raise TypeError("target must share inputs device and dtype")
        if not torch.isfinite(target).all():
            raise ValueError("target contains NaN or Inf")
        rate = self.config.learning_rate if learning_rate is None else learning_rate
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise TypeError("learning_rate must be numeric")
        if not math.isfinite(float(rate)) or rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")

        latent = self.features(inputs)
        prediction = self.forward(inputs, state)
        error = target - prediction
        update = float(rate) * latent.unsqueeze(-1) * error.unsqueeze(1)
        candidate = state.fast_weights + update
        norms = torch.linalg.vector_norm(candidate.float(), dim=(1, 2), keepdim=True)
        scale = (
            self.config.max_fast_norm
            / norms.clamp_min(self.config.max_fast_norm)
        ).to(dtype=candidate.dtype)
        bounded = candidate * scale
        next_state = MicrobrainState(bounded)
        diagnostics = {
            "prediction_error_norm": torch.linalg.vector_norm(error.float(), dim=-1),
            "fast_weight_norm": torch.linalg.vector_norm(bounded.float(), dim=(1, 2)),
            "update_norm": torch.linalg.vector_norm(update.float(), dim=(1, 2)),
        }
        return prediction, next_state, diagnostics

    def reset(self, state: MicrobrainState, rows: Optional[Tensor] = None) -> MicrobrainState:
        """Return a zeroed state, optionally resetting selected batch streams."""
        if not isinstance(state, MicrobrainState) or not isinstance(state.fast_weights, Tensor):
            raise TypeError("state must be a MicrobrainState")
        if rows is None:
            return MicrobrainState(torch.zeros_like(state.fast_weights))
        if not isinstance(rows, Tensor) or rows.dtype != torch.bool or tuple(rows.shape) != (state.fast_weights.shape[0],):
            raise TypeError("rows must be a boolean [batch] tensor")
        if rows.device != state.fast_weights.device:
            raise ValueError("rows and state must share a device")
        return MicrobrainState(torch.where(
            rows[:, None, None], torch.zeros_like(state.fast_weights), state.fast_weights
        ))


__all__ = ["MicrobrainConfig", "MicrobrainState", "Rank16FastWeightMicrobrain"]
