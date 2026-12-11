# SPDX-License-Identifier: Apache-2.0
"""Optional signed-power readout ablation for QZ1 V2 memory."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def signed_power_readout(x: Tensor, power: float = 2.0) -> Tensor:
    """Apply sign(x) * abs(x)**power; exact zero remains exactly zero.

    Power must be at least one so the derivative remains finite at zero.
    The function intentionally performs no hidden normalization or clipping:
    scale changes are part of the ablation and must be reported explicitly.
    """
    if not isinstance(x, Tensor) or not torch.is_floating_point(x):
        raise TypeError("x must be a floating-point tensor")
    if isinstance(power, bool) or not isinstance(power, (int, float)):
        raise TypeError("power must be numeric")
    if not math.isfinite(float(power)) or power < 1.0:
        raise ValueError("power must be finite and at least 1.0")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("x must contain only finite values")
    return torch.sign(x) * torch.abs(x).pow(float(power))


__all__ = ["signed_power_readout"]
