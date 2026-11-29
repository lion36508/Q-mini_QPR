# SPDX-License-Identifier: Apache-2.0
"""Supervised objectives for Q-Mini-LDL cognitive execution traces."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from .cognitive import CognitiveControlOutput


@dataclass(frozen=True)
class CognitiveTargets:
    """Token-aligned action and optional execution-trace supervision.

    Class targets use ignore_index at positions where a field is not trained.
    Regression masks explicitly identify valid uncertainty/residual labels.
    """

    actions: Tensor
    opcodes: Optional[Tensor] = None
    src1: Optional[Tensor] = None
    src2: Optional[Tensor] = None
    dst: Optional[Tensor] = None
    uncertainty: Optional[Tensor] = None
    residual: Optional[Tensor] = None
    uncertainty_mask: Optional[Tensor] = None
    residual_mask: Optional[Tensor] = None


@dataclass(frozen=True)
class CognitiveLossOutput:
    total: Tensor
    action: Tensor
    opcode: Tensor
    src1: Tensor
    src2: Tensor
    dst: Tensor
    uncertainty: Tensor
    residual: Tensor


def _classification_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    name: str,
    ignore_index: int,
    token_mask: Optional[Tensor] = None,
) -> Tensor:
    if not isinstance(targets, Tensor):
        raise TypeError(f"{name} targets must be a torch.Tensor")
    if targets.shape != logits.shape[:2]:
        raise ValueError(f"{name} targets must have shape [batch, time]")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} targets must use torch.int32 or torch.int64")
    if targets.device != logits.device:
        raise ValueError(f"{name} targets and logits must share a device")
    if token_mask is not None:
        if not isinstance(token_mask, Tensor) or token_mask.shape != targets.shape:
            raise ValueError(f"{name} token_mask must have shape [batch, time]")
        if token_mask.dtype != torch.bool or token_mask.device != logits.device:
            raise TypeError(f"{name} token_mask must be boolean and share logits device")
        targets = targets.masked_fill(~token_mask, ignore_index)
    invalid = (targets != ignore_index) & (
        (targets < 0) | (targets >= logits.shape[-1])
    )
    if bool(invalid.any()):
        raise ValueError(f"{name} targets contain an out-of-range class")
    flattened = targets.to(dtype=torch.long).reshape(-1)
    if not bool((flattened != ignore_index).any()):
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        flattened,
        ignore_index=ignore_index,
    )


def _regression_loss(
    prediction: Tensor,
    target: Optional[Tensor],
    *,
    name: str,
    device: torch.device,
    mask: Optional[Tensor] = None,
    token_mask: Optional[Tensor] = None,
    bounded_unit: bool = False,
) -> Tensor:
    if target is None:
        if mask is not None:
            raise ValueError(f"{name} mask cannot be set without targets")
        return prediction.sum() * 0.0
    if not isinstance(target, Tensor):
        raise TypeError(f"{name} target must be a torch.Tensor")
    if target.shape != prediction.shape:
        raise ValueError(f"{name} target must have shape [batch, time]")
    if target.device != device:
        raise ValueError(f"{name} target and prediction must share a device")
    if not torch.is_floating_point(target):
        raise TypeError(f"{name} target must use a floating-point dtype")

    if mask is None:
        valid = torch.ones_like(target, dtype=torch.bool)
    else:
        if not isinstance(mask, Tensor) or mask.shape != prediction.shape:
            raise ValueError(f"{name} mask must have shape [batch, time]")
        if mask.device != device or mask.dtype != torch.bool:
            raise TypeError(f"{name} mask must be boolean and share prediction device")
        valid = mask
    if token_mask is not None:
        if not isinstance(token_mask, Tensor) or token_mask.shape != prediction.shape:
            raise ValueError(f"{name} token_mask must have shape [batch, time]")
        if token_mask.device != device or token_mask.dtype != torch.bool:
            raise TypeError(f"{name} token_mask must be boolean and share prediction device")
        valid = valid & token_mask
    if not bool(valid.any()):
        return prediction.sum() * 0.0

    selected = target[valid]
    if not bool(torch.isfinite(selected).all()):
        raise ValueError(f"{name} target contains NaN or Inf in supervised positions")
    if bool((selected < 0).any()):
        raise ValueError(f"{name} target must be non-negative")
    if bounded_unit and bool((selected > 1).any()):
        raise ValueError(f"{name} target must be in [0, 1]")
    return F.smooth_l1_loss(prediction.float()[valid], selected.float())


def compute_cognitive_loss(
    output: CognitiveControlOutput,
    targets: CognitiveTargets,
    *,
    ignore_index: int = -100,
    action_weight: float = 1.0,
    opcode_weight: float = 1.0,
    register_weight: float = 1.0,
    uncertainty_weight: float = 0.1,
    residual_weight: float = 0.1,
    token_mask: Optional[Tensor] = None,
) -> CognitiveLossOutput:
    """Compute trace-supervised action, instruction, and calibration losses."""
    if not isinstance(targets, CognitiveTargets):
        raise TypeError("targets must be a CognitiveTargets instance")
    if token_mask is not None:
        if not isinstance(token_mask, Tensor) or token_mask.shape != output.action_logits.shape[:2]:
            raise ValueError("token_mask must have shape [batch, time]")
        if token_mask.dtype != torch.bool or token_mask.device != output.action_logits.device:
            raise TypeError("token_mask must be boolean and share output device")
    for weight, name in (
        (action_weight, "action_weight"),
        (opcode_weight, "opcode_weight"),
        (register_weight, "register_weight"),
        (uncertainty_weight, "uncertainty_weight"),
        (residual_weight, "residual_weight"),
    ):
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or weight < 0.0
        ):
            raise ValueError(f"{name} must be finite and non-negative")

    action = _classification_loss(
        output.action_logits, targets.actions,
        name="action", ignore_index=ignore_index, token_mask=token_mask,
    )
    opcode = (
        _classification_loss(output.opcode_logits, targets.opcodes,
                             name="opcode", ignore_index=ignore_index, token_mask=token_mask)
        if targets.opcodes is not None else output.opcode_logits.sum() * 0.0
    )
    src1 = (
        _classification_loss(output.src1_logits, targets.src1,
                             name="src1", ignore_index=ignore_index, token_mask=token_mask)
        if targets.src1 is not None else output.src1_logits.sum() * 0.0
    )
    src2 = (
        _classification_loss(output.src2_logits, targets.src2,
                             name="src2", ignore_index=ignore_index, token_mask=token_mask)
        if targets.src2 is not None else output.src2_logits.sum() * 0.0
    )
    dst = (
        _classification_loss(output.dst_logits, targets.dst,
                             name="dst", ignore_index=ignore_index, token_mask=token_mask)
        if targets.dst is not None else output.dst_logits.sum() * 0.0
    )
    uncertainty = _regression_loss(
        output.uncertainty, targets.uncertainty, name="uncertainty",
        device=output.uncertainty.device,
        mask=targets.uncertainty_mask,
        token_mask=token_mask,
        bounded_unit=True,
    )
    residual = _regression_loss(
        output.residual, targets.residual, name="residual",
        device=output.residual.device,
        mask=targets.residual_mask,
        token_mask=token_mask,
    )

    total = (
        action_weight * action
        + opcode_weight * opcode
        + register_weight * (src1 + src2 + dst)
        + uncertainty_weight * uncertainty
        + residual_weight * residual
    )
    return CognitiveLossOutput(
        total, action, opcode, src1, src2, dst, uncertainty, residual
    )
