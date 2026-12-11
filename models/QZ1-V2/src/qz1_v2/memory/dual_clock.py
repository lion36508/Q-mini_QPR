# SPDX-License-Identifier: Apache-2.0
"""Dual-clock value-channel retention for QZ1 V2 memory banks.

Channels are divided deterministically into near-pinned anchors and
log-spaced working-memory decay poles. This is a finite exponential mixture,
not an exact power-law kernel. The helper is separate from the V2 sparse-bank
module until integrated ablations establish the best placement of retention.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class DualClockConfig:
    anchor_fraction: float = 0.25
    anchor_retention: float = 0.9999
    num_decay_poles: int = 4
    tau_min: float = 8.0
    tau_max: float = 4096.0

    def __post_init__(self) -> None:
        for value, name in (
            (self.anchor_fraction, "anchor_fraction"),
            (self.anchor_retention, "anchor_retention"),
            (self.tau_min, "tau_min"),
            (self.tau_max, "tau_max"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 < self.anchor_fraction < 1.0:
            raise ValueError("anchor_fraction must be in (0, 1)")
        if not 0.9999 <= self.anchor_retention <= 1.0:
            raise ValueError("anchor_retention must be in [0.9999, 1.0]")
        if isinstance(self.num_decay_poles, bool) or not isinstance(self.num_decay_poles, int):
            raise TypeError("num_decay_poles must be an integer")
        if self.num_decay_poles < 2:
            raise ValueError("num_decay_poles must be at least 2")
        if self.tau_min <= 0.0 or self.tau_max <= self.tau_min:
            raise ValueError("require 0 < tau_min < tau_max")


class DualClockRetention:
    """Deterministic anchor + multi-pole channel retention.

    State layout for apply() is [batch, banks, heads, value_dim, key_dim].
    active_mask may be [batch, banks] or [batch, banks, heads]. Inactive
    banks are returned bit-for-bit unchanged, including their anchor channels.
    """

    def __init__(self, config: Optional[DualClockConfig] = None) -> None:
        self.config = DualClockConfig() if config is None else config
        if not isinstance(self.config, DualClockConfig):
            raise TypeError("config must be a DualClockConfig")

    def channel_layout(self, value_dim: int) -> tuple[tuple[Optional[int], ...], int]:
        """Return (pole ID per channel; None for anchors, anchor_count)."""
        if isinstance(value_dim, bool) or not isinstance(value_dim, int):
            raise TypeError("value_dim must be an integer")
        if value_dim <= 0:
            raise ValueError("value_dim must be positive")
        anchor_count = int(math.floor(value_dim * self.config.anchor_fraction + 0.5))
        if anchor_count <= 0 or anchor_count >= value_dim:
            raise ValueError("value_dim cannot allocate both anchor and working channels")
        working_count = value_dim - anchor_count
        if working_count < self.config.num_decay_poles:
            raise ValueError(
                "value_dim leaves fewer working channels than configured decay poles"
            )
        layout: list[Optional[int]] = [None] * anchor_count
        layout.extend(index % self.config.num_decay_poles for index in range(working_count))
        return tuple(layout), anchor_count

    def time_constants(self, *, device: torch.device | str = "cpu") -> Tensor:
        """Return strictly increasing log-spaced positive working time constants."""
        log_min = math.log(self.config.tau_min)
        log_max = math.log(self.config.tau_max)
        logs = [
            log_min + (log_max - log_min) * index / (self.config.num_decay_poles - 1)
            for index in range(self.config.num_decay_poles)
        ]
        return torch.tensor([math.exp(value) for value in logs], dtype=torch.float64, device=device)

    def retention_vector(
        self,
        value_dim: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Return one retention coefficient per value channel."""
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("retention dtype must be floating point")
        layout, _ = self.channel_layout(value_dim)
        pole_retention = torch.exp(-1.0 / self.time_constants(device=device))
        values = [
            self.config.anchor_retention if pole is None
            else float(pole_retention[pole].item())
            for pole in layout
        ]
        return torch.tensor(values, device=device, dtype=dtype)

    def apply(self, state: Tensor, active_mask: Optional[Tensor] = None) -> Tensor:
        """Apply value-channel decay without mutating state or decaying inactive banks."""
        if not isinstance(state, Tensor) or state.ndim != 5:
            raise ValueError("state must have shape [batch, banks, heads, value_dim, key_dim]")
        if not torch.is_floating_point(state):
            raise TypeError("state must be floating point")
        if not bool(torch.isfinite(state).all()):
            raise ValueError("state must contain only finite values")
        batch, banks, heads, value_dim, _ = state.shape
        retention = self.retention_vector(
            value_dim, device=state.device, dtype=state.dtype
        ).view(1, 1, 1, value_dim, 1)
        decayed = state * retention
        if active_mask is None:
            return decayed
        if not isinstance(active_mask, Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean tensor")
        if active_mask.device != state.device:
            raise ValueError("active_mask and state must share a device")
        if tuple(active_mask.shape) == (batch, banks):
            mask = active_mask.view(batch, banks, 1, 1, 1)
        elif tuple(active_mask.shape) == (batch, banks, heads):
            mask = active_mask.view(batch, banks, heads, 1, 1)
        else:
            raise ValueError("active_mask must have shape [batch,banks] or [batch,banks,heads]")
        return torch.where(mask, decayed, state)

    def empirical_profile(
        self,
        value_dim: int,
        steps: Sequence[int],
        *,
        device: torch.device | str = "cpu",
    ) -> tuple[float, ...]:
        """Measure mean channel retention after each requested event count."""
        if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
            raise TypeError("steps must be a sequence of non-negative integers")
        retention = self.retention_vector(value_dim, device=device, dtype=torch.float64)
        profile: list[float] = []
        for step in steps:
            if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                raise ValueError("each step must be a non-negative integer")
            profile.append(float(retention.pow(step).mean().item()))
        return tuple(profile)

    def fit_powerlaw_profile(
        self,
        value_dim: int,
        steps: Sequence[int],
        *,
        device: torch.device | str = "cpu",
    ) -> dict[str, object]:
        """Fit a log-log line to the finite-horizon retention profile.

        Returns the fitted gamma and RMS log residual as diagnostics only.
        The fit does not make a finite exponential mixture an exact power law.
        Step zero is excluded because log(0) is undefined.
        """
        selected = [step for step in steps if isinstance(step, int) and not isinstance(step, bool) and step > 0]
        if len(selected) < 2 or len(selected) != len(steps):
            raise ValueError("steps must contain at least two positive integer values")
        retention = self.empirical_profile(value_dim, selected, device=device)
        x = [math.log(float(step)) for step in selected]
        y = [math.log(max(value, 1e-300)) for value in retention]
        x_mean = sum(x) / len(x)
        y_mean = sum(y) / len(y)
        denominator = sum((item - x_mean) ** 2 for item in x)
        if denominator <= 0.0:
            raise ValueError("steps must contain at least two distinct values")
        slope = sum((xv - x_mean) * (yv - y_mean) for xv, yv in zip(x, y)) / denominator
        intercept = y_mean - slope * x_mean
        residuals = [yv - (intercept + slope * xv) for xv, yv in zip(x, y)]
        rms = math.sqrt(sum(item * item for item in residuals) / len(residuals))
        total = sum((item - y_mean) ** 2 for item in y)
        r_squared = 1.0 if total == 0.0 else 1.0 - sum(item * item for item in residuals) / total
        return {
            "steps": tuple(selected),
            "retention": retention,
            "gamma": -slope,
            "log_rms_residual": rms,
            "r_squared": r_squared,
            "horizon": (min(selected), max(selected)),
        }


__all__ = ["DualClockConfig", "DualClockRetention"]
