# SPDX-License-Identifier: Apache-2.0
"""Trainable five-symbol Group-64 quantization and Add/Sub reference operators.

These are research references, not optimized kernels. The v2 symbol thresholds
are explicit and independent of the older qz1.quantization v1 tie convention.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .quantization import (
    CODEBOOK,
    DEFAULT_GROUP_SIZE,
    decode_csd_scale,
    encode_csd_scale,
    pack_base5,
    pack_scale6bit,
)


def liquid_alpha_schedule(
    step: int,
    total_steps: int,
    *,
    alpha_init: float = 0.20,
    hold_frac: float = 0.75,
) -> float:
    """Cosine hardness ramp, reaching alpha=1 at hold_frac * total_steps."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    for value, name in ((alpha_init, "alpha_init"), (hold_frac, "hold_frac")):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if not 0.0 <= alpha_init <= 1.0:
        raise ValueError("alpha_init must be in [0, 1]")
    if not 0.0 < hold_frac <= 1.0:
        raise ValueError("hold_frac must be in (0, 1]")
    progress = min(1.0, step / (hold_frac * total_steps))
    cosine = 0.5 * (1.0 - math.cos(math.pi * progress))
    return float(alpha_init + (1.0 - alpha_init) * cosine)


def _validate_alpha(alpha: float | Tensor, *, device: torch.device) -> Tensor:
    if isinstance(alpha, Tensor):
        if not torch.is_floating_point(alpha):
            raise TypeError("alpha tensor must be floating point")
        if alpha.numel() != 1:
            raise ValueError("alpha must be a scalar value or scalar tensor")
        result = alpha.to(device=device, dtype=torch.float32)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("alpha must be finite")
        if bool(((result < 0.0) | (result > 1.0)).any()):
            raise ValueError("alpha must be in [0, 1]")
        return result
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be numeric")
    if not math.isfinite(float(alpha)) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    return torch.tensor(float(alpha), device=device, dtype=torch.float32)


def _quantize_normalized_v2(values: Tensor) -> Tensor:
    """Vectorized version-2 threshold map; input must be finite float32."""
    codes = torch.full(values.shape, 2, device=values.device, dtype=torch.long)
    codes = torch.where(values <= -1.0, 0, codes)
    codes = torch.where((values > -1.0) & (values <= -0.25), 1, codes)
    codes = torch.where((values > 0.25) & (values <= 1.0), 3, codes)
    codes = torch.where(values > 1.0, 4, codes)
    return codes


def _codebook_tensor(*, device: torch.device) -> Tensor:
    return torch.tensor(CODEBOOK, device=device, dtype=torch.float32)


class _LiquidWeightSTE(torch.autograd.Function):
    """Specified liquid STE with optional exact freeze mask."""

    @staticmethod
    def forward(ctx, weight: Tensor, quantized: Tensor, alpha: Tensor,
                in_range: Tensor, frozen: Tensor) -> Tensor:
        if alpha.numel() != 1:
            raise ValueError("alpha must be scalar")
        ctx.save_for_backward(weight, quantized, alpha, in_range, frozen)
        return weight * (1.0 - alpha) + quantized * alpha

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        weight, quantized, alpha, in_range, frozen = ctx.saved_tensors
        surrogate = (1.0 - alpha) + alpha * in_range.to(dtype=weight.dtype)
        grad_weight = grad_output * surrogate
        grad_weight = torch.where(frozen, torch.zeros_like(grad_weight), grad_weight)
        grad_alpha = (grad_output * (quantized - weight)).sum().reshape_as(alpha)
        return grad_weight, None, grad_alpha, None, None


class RMSNorm(nn.Module):
    """RMSNorm using float32 accumulation for low-precision inputs."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise TypeError("eps must be numeric")
        if not math.isfinite(float(eps)) or eps <= 0.0:
            raise ValueError("eps must be finite and positive")
        self.dim = dim
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor) or x.ndim < 1 or x.shape[-1] != self.dim:
            raise ValueError(f"x must have last dimension {self.dim}")
        if not torch.is_floating_point(x):
            raise TypeError("RMSNorm input must be floating point")
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class GroupLiquidLinear(nn.Module):
    """Groupwise Q5-v2 linear layer with a liquid straight-through estimator.

    Weights are grouped independently per output row. The final partial input
    group is right-padded with zeros. The CSD path uses the six-bit scale
    reference and therefore saturates scales above the representable maximum
    14.0. This module is a correctness/QAT reference, not a packed inference
    kernel.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = DEFAULT_GROUP_SIZE,
        use_csd_scale: bool = True,
    ) -> None:
        super().__init__()
        for value, name in (
            (in_features, "in_features"),
            (out_features, "out_features"),
            (group_size, "group_size"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not isinstance(bias, bool) or not isinstance(use_csd_scale, bool):
            raise TypeError("bias and use_csd_scale must be boolean")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_csd_scale = use_csd_scale
        self.padded_features = (
            (in_features + group_size - 1) // group_size
        ) * group_size
        self.num_groups = self.padded_features // group_size
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def _quantized_components(self):
        """Return v2 codes, decoded scales, qhat and in-range mask; no gradients."""
        with torch.no_grad():
            weight = self.weight.detach().float()
            padded = F.pad(weight, (0, self.padded_features - self.in_features))
            grouped = padded.reshape(
                self.out_features, self.num_groups, self.group_size
            )
            eps = 1e-8
            mean_abs = grouped.abs().mean(dim=-1)
            mean_rms = torch.sqrt(grouped.square().mean(dim=-1) + eps)
            kappa = mean_rms / (mean_abs + eps)
            c_adapt = (
                1.4217 + 3.5 * (kappa - math.sqrt(math.pi / 2.0))
            ).clamp(1.25, 2.45)
            scale0 = (c_adapt * mean_abs).clamp_min(1e-6)
            initial_units = grouped / scale0.unsqueeze(-1)
            initial_codes = _quantize_normalized_v2(initial_units)
            codebook = _codebook_tensor(device=weight.device)
            initial_quantized = codebook[initial_codes]
            numerator = (grouped * initial_quantized).sum(dim=-1)
            denominator = initial_quantized.square().sum(dim=-1)
            scale_lm = torch.where(
                denominator > 0.0,
                numerator / denominator.clamp_min(eps),
                scale0,
            )
            scales = scale_lm.clamp(2.0 ** -12, 16.0)

            scale_codes = None
            if self.use_csd_scale:
                flat_scales = scales.reshape(-1).tolist()
                flat_codes = [encode_csd_scale(float(value)) for value in flat_scales]
                scale_codes = torch.tensor(
                    flat_codes, device=weight.device, dtype=torch.long
                ).reshape(self.out_features, self.num_groups)
                decoded = [
                    decode_csd_scale(int(value)) for value in flat_codes
                ]
                scales = torch.tensor(
                    decoded, device=weight.device, dtype=torch.float32
                ).reshape(self.out_features, self.num_groups)

            normalized = grouped / scales.unsqueeze(-1)
            codes = _quantize_normalized_v2(normalized)
            quantized = codebook[codes] * scales.unsqueeze(-1)
            in_range = normalized.abs() <= 1.5
            quantized_flat = quantized.reshape(self.out_features, self.padded_features)
            in_range_flat = in_range.reshape(self.out_features, self.padded_features)
            quantized_flat = quantized_flat[:, :self.in_features]
            in_range_flat = in_range_flat[:, :self.in_features]
            return codes, scales, quantized_flat, in_range_flat, scale_codes

    def forward(self, x: Tensor, alpha: float | Tensor = 1.0) -> Tensor:
        if not isinstance(x, Tensor) or x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"x must have last dimension {self.in_features}")
        if not torch.is_floating_point(x):
            raise TypeError("GroupLiquidLinear input must be floating point")
        alpha_tensor = _validate_alpha(alpha, device=self.weight.device)
        _, _, quantized, in_range, _ = self._quantized_components()
        effective = _LiquidWeightSTE.apply(
            self.weight,
            quantized.to(dtype=self.weight.dtype),
            alpha_tensor,
            in_range,
            torch.zeros_like(in_range),
        )
        return F.linear(
            x,
            effective.to(dtype=x.dtype),
            None if self.bias is None else self.bias.to(dtype=x.dtype),
        )

    def oscillation_dampening_loss(self, alpha: float | Tensor) -> Tensor:
        """Issue #4 dampening objective using detached quantized symbols."""
        alpha_tensor = _validate_alpha(alpha, device=self.weight.device)
        with torch.no_grad():
            codes, scales, _, _, _ = self._quantized_components()
            padded = F.pad(
                self.weight.detach().float(),
                (0, self.padded_features - self.in_features),
            ).reshape(self.out_features, self.num_groups, self.group_size)
            quantized = _codebook_tensor(device=self.weight.device)[codes] * scales.unsqueeze(-1)
        clipped = torch.maximum(
            torch.minimum(padded, 1.5 * scales.unsqueeze(-1)),
            -1.5 * scales.unsqueeze(-1),
        )
        return alpha_tensor * (clipped - quantized).square().mean()

    def export_packed_components(self) -> dict[str, object]:
        """Export deterministic Q5 symbols and optional six-bit scales.

        The returned payload is a reference component dictionary, not a QMA
        archive. Tensor order is output-row, then group, then within-group.
        """
        codes, scales, _, _, scale_codes = self._quantized_components()
        flat_codes = tuple(int(value) for value in codes.reshape(-1).cpu().tolist())
        flat_scales = tuple(float(value) for value in scales.reshape(-1).cpu().tolist())
        result: dict[str, object] = {
            "format": "qz1-q5-v2-csd6" if self.use_csd_scale else "qz1-q5-v2-fp32scale",
            "codebook_id": "qz1-five-level-v2",
            "shape": (self.out_features, self.in_features),
            "padded_shape": (self.out_features, self.padded_features),
            "group_size": self.group_size,
            "n_elems": len(flat_codes),
            "valid_n_elems": self.out_features * self.in_features,
            "codes": flat_codes,
            "weight_bytes": pack_base5(flat_codes),
            "scales": flat_scales,
        }
        if scale_codes is not None:
            scale_ids = tuple(
                int(value) for value in scale_codes.reshape(-1).cpu().tolist()
            )
            result["scale_codes"] = scale_ids
            result["scale_bytes"] = pack_scale6bit(scale_ids)
        else:
            result["scale_codes"] = None
            result["scale_bytes"] = None
        return result


def matmul_5sym_addsub(
    x: Tensor,
    codes: Tensor,
    scale_6bit: Tensor,
    *,
    in_features: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    bias: Optional[Tensor] = None,
) -> Tensor:
    """Two-accumulator Add/Sub reference using shift-add CSD scale branches.

    codes must be [out_features, groups, group_size], and scale_6bit must be
    [out_features, groups]. This implementation uses torch.where reductions,
    ldexp and additions/subtractions. It is not evidence of a physical
    multiplier-free datapath or a performance-optimized kernel.
    """
    if not isinstance(x, Tensor) or x.ndim < 1 or x.shape[-1] != in_features:
        raise ValueError("x must have shape [..., in_features]")
    if not torch.is_floating_point(x):
        raise TypeError("x must be floating point")
    if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features <= 0:
        raise ValueError("in_features must be a positive integer")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    if not isinstance(codes, Tensor) or codes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("codes must be an integer tensor")
    if not isinstance(scale_6bit, Tensor) or scale_6bit.dtype not in (
        torch.int8, torch.int16, torch.int32, torch.int64
    ):
        raise TypeError("scale_6bit must be an integer tensor")
    out_features = codes.shape[0] if codes.ndim == 3 else -1
    padded_features = ((in_features + group_size - 1) // group_size) * group_size
    groups = padded_features // group_size
    if tuple(codes.shape) != (out_features, groups, group_size):
        raise ValueError("codes must have shape [out_features, groups, group_size]")
    if tuple(scale_6bit.shape) != (out_features, groups):
        raise ValueError("scale_6bit must have shape [out_features, groups]")
    if codes.device != x.device or scale_6bit.device != x.device:
        raise ValueError("x, codes and scale_6bit must share a device")
    if bool(((codes < 0) | (codes > 4)).any()):
        raise ValueError("symbol codes must be in [0, 4]")
    if bool(((scale_6bit < 0) | (scale_6bit > 63)).any()):
        raise ValueError("scale_6bit codes must be in [0, 63]")
    if bias is not None:
        if not isinstance(bias, Tensor) or tuple(bias.shape) != (out_features,):
            raise ValueError("bias must have shape [out_features]")
        if bias.device != x.device:
            raise ValueError("bias and x must share a device")

    batch_shape = x.shape[:-1]
    padded_x = F.pad(x, (0, padded_features - in_features))
    grouped_x = padded_x.reshape(*batch_shape, groups, group_size).unsqueeze(-3)
    code_view = codes.reshape(*([1] * len(batch_shape)), out_features, groups, group_size)
    a_half = (
        torch.where(code_view == 3, grouped_x, 0.0).sum(dim=-1)
        - torch.where(code_view == 1, grouped_x, 0.0).sum(dim=-1)
    )
    a_one_half = (
        torch.where(code_view == 4, grouped_x, 0.0).sum(dim=-1)
        - torch.where(code_view == 0, grouped_x, 0.0).sum(dim=-1)
    )
    z = torch.ldexp(a_half + a_one_half, -1) + a_one_half

    mantissa_codes = (scale_6bit & 0x03).reshape(
        *([1] * len(batch_shape)), out_features, groups
    )
    exponents = ((scale_6bit >> 2) - 12).to(dtype=torch.int32).reshape(
        *([1] * len(batch_shape)), out_features, groups
    )
    shift_minus_two = torch.tensor(-2, device=x.device, dtype=torch.int32)
    shift_minus_one = torch.tensor(-1, device=x.device, dtype=torch.int32)
    shift_plus_one = torch.tensor(1, device=x.device, dtype=torch.int32)
    m0 = z
    m1 = z + torch.ldexp(z, shift_minus_two)
    m2 = z + torch.ldexp(z, shift_minus_one)
    m3 = torch.ldexp(z, shift_plus_one) - torch.ldexp(z, shift_minus_two)
    scaled_groups = torch.where(
        mantissa_codes == 0, m0,
        torch.where(
            mantissa_codes == 1, m1,
            torch.where(mantissa_codes == 2, m2, m3),
        ),
    )
    output = torch.ldexp(scaled_groups, exponents).sum(dim=-1)
    if bias is not None:
        output = output + bias.to(dtype=output.dtype)
    return output.to(dtype=x.dtype)


__all__ = [
    "GroupLiquidLinear",
    "RMSNorm",
    "liquid_alpha_schedule",
    "matmul_5sym_addsub",
]
