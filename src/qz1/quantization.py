# SPDX-License-Identifier: Apache-2.0
"""Five-symbol quantization and base-5 packing reference kernels.

The codebook and threshold convention follow the QZ1 design specification.
The byte mapping is a new reference format; it is NOT claimed compatible
with any historical .qma archive.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

CODEBOOK: tuple[float, ...] = (-1.5, -0.5, 0.0, 0.5, 1.5)
CODEBOOK_ID = "qz1-five-level-v1"
DEFAULT_GROUP_SIZE = 64
DEFAULT_SCALE_MULTIPLIER = 1.4
DEFAULT_MIN_SCALE = 1e-8


def _finite_real(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


def quantize_symbol(value: float) -> int:
    """Map one normalized value to an ascending code ID in [0, 4].

    Tie policy:
      u < -1.0          -> -1.5
      -1.0 <= u < -0.25 -> -0.5
      -0.25 <= u <= 0.25 -> 0
      0.25 < u <= 1.0   -> +0.5
      u > 1.0           -> +1.5
    """
    u = _finite_real(value, name="value")
    if u < -1.0:
        return 0
    if u < -0.25:
        return 1
    if u <= 0.25:
        return 2
    if u <= 1.0:
        return 3
    return 4


@dataclass(frozen=True, slots=True)
class QuantizedTensor:
    """Immutable flattened Group-N representation.

    Scales are Python floats in this reference object. Their on-disk dtype is
    deliberately unspecified until a versioned archive schema is adopted.
    """

    codes: tuple[int, ...]
    scales: tuple[float, ...]
    original_length: int
    group_size: int = DEFAULT_GROUP_SIZE
    scale_multiplier: float = DEFAULT_SCALE_MULTIPLIER
    min_scale: float = DEFAULT_MIN_SCALE

    def __post_init__(self) -> None:
        codes = tuple(self.codes)
        scales = tuple(self.scales)
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "scales", scales)

        if isinstance(self.original_length, bool) or not isinstance(self.original_length, int):
            raise TypeError("original_length must be an integer")
        if self.original_length < 0:
            raise ValueError("original_length cannot be negative")
        group_size = _positive_int(self.group_size, name="group_size")
        multiplier = _finite_real(self.scale_multiplier, name="scale_multiplier")
        minimum = _finite_real(self.min_scale, name="min_scale")
        if multiplier <= 0:
            raise ValueError("scale_multiplier must be greater than zero")
        if minimum <= 0:
            raise ValueError("min_scale must be greater than zero")
        if len(codes) != self.original_length:
            raise ValueError("codes length does not match original_length")

        expected_groups = (self.original_length + group_size - 1) // group_size
        if len(scales) != expected_groups:
            raise ValueError("scales length does not match group count")
        for index, code in enumerate(codes):
            if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 4:
                raise ValueError(f"codes[{index}] must be an integer in [0, 4]")
        for index, scale in enumerate(scales):
            checked = _finite_real(scale, name=f"scales[{index}]")
            if checked <= 0:
                raise ValueError(f"scales[{index}] must be greater than zero")


def quantize_groupwise(
    values: Sequence[float] | Iterable[float],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_multiplier: float = DEFAULT_SCALE_MULTIPLIER,
    min_scale: float = DEFAULT_MIN_SCALE,
) -> QuantizedTensor:
    """Quantize flat values using max(min_scale, multiplier * mean(abs(group))).

    Consecutive groups are used. A partial final group uses its actual length.
    Empty input is valid and yields empty codes and scales.
    """
    size = _positive_int(group_size, name="group_size")
    multiplier = _finite_real(scale_multiplier, name="scale_multiplier")
    minimum = _finite_real(min_scale, name="min_scale")
    if multiplier <= 0:
        raise ValueError("scale_multiplier must be greater than zero")
    if minimum <= 0:
        raise ValueError("min_scale must be greater than zero")

    materialized = tuple(
        _finite_real(value, name=f"values[{index}]")
        for index, value in enumerate(values)
    )
    codes: list[int] = []
    scales: list[float] = []

    for start in range(0, len(materialized), size):
        group = materialized[start : start + size]
        peak = max(abs(value) for value in group)
        # Divide by the peak before summing so a group of large, finite values
        # does not overflow merely because its unscaled absolute sum does.
        mean_abs = (
            0.0
            if peak == 0.0
            else peak * (math.fsum(abs(value) / peak for value in group) / len(group))
        )
        scale = max(minimum, multiplier * mean_abs)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("computed quantization scale is invalid")
        scales.append(scale)
        codes.extend(quantize_symbol(value / scale) for value in group)

    return QuantizedTensor(
        codes=tuple(codes),
        scales=tuple(scales),
        original_length=len(materialized),
        group_size=size,
        scale_multiplier=multiplier,
        min_scale=minimum,
    )


def dequantize_groupwise(quantized: QuantizedTensor) -> tuple[float, ...]:
    """Reconstruct values from a validated QuantizedTensor."""
    if not isinstance(quantized, QuantizedTensor):
        raise TypeError("quantized must be a QuantizedTensor")
    output: list[float] = []
    for index, code in enumerate(quantized.codes):
        group_index = index // quantized.group_size
        value = quantized.scales[group_index] * CODEBOOK[code]
        if not math.isfinite(value):
            raise ValueError(f"reconstructed value at index {index} is not finite")
        output.append(value)
    return tuple(output)


def pack_base5(symbol_ids: Iterable[int]) -> bytes:
    """Pack three code IDs per byte using byte = c0 + 5*c1 + 25*c2.

    An incomplete final triple is padded with zero IDs. Persist the original
    symbol count, which is mandatory to distinguish data from padding.
    """
    ids: list[int] = []
    for index, value in enumerate(symbol_ids):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"symbol_ids[{index}] must be an integer")
        if not 0 <= value <= 4:
            raise ValueError(f"symbol_ids[{index}] must be in [0, 4]")
        ids.append(value)

    packed = bytearray()
    for start in range(0, len(ids), 3):
        c0 = ids[start]
        c1 = ids[start + 1] if start + 1 < len(ids) else 0
        c2 = ids[start + 2] if start + 2 < len(ids) else 0
        packed.append(c0 + 5 * c1 + 25 * c2)
    return bytes(packed)


def unpack_base5(
    payload: bytes | bytearray | memoryview, symbol_count: int
) -> tuple[int, ...]:
    """Decode a canonical base-5 stream and reject malformed padding/length."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes, bytearray, or memoryview")
    if isinstance(symbol_count, bool) or not isinstance(symbol_count, int):
        raise TypeError("symbol_count must be an integer")
    if symbol_count < 0:
        raise ValueError("symbol_count cannot be negative")

    raw = bytes(payload)
    expected_bytes = (symbol_count + 2) // 3
    if len(raw) != expected_bytes:
        raise ValueError(
            f"payload length mismatch: expected {expected_bytes} bytes, got {len(raw)}"
        )

    decoded: list[int] = []
    for byte_index, packed in enumerate(raw):
        if packed > 124:
            raise ValueError(f"payload byte {byte_index} is outside the base-5 range")
        # Exact reciprocal-multiply decoder for the canonical byte range.
        # For every packed in [0, 124], floor(packed / 5) equals
        # (packed * 205) >> 10. The quotient is at most 24, so the same
        # identity safely decodes its second base-5 digit.
        q1 = (packed * 205) >> 10
        c0 = packed - ((q1 << 2) + q1)
        c2 = (q1 * 205) >> 10
        c1 = q1 - ((c2 << 2) + c2)
        digits = (c0, c1, c2)
        remaining = symbol_count - len(decoded)
        take = min(3, remaining)
        decoded.extend(digits[:take])
        if any(digits[take:]):
            raise ValueError(f"payload byte {byte_index} has non-zero padding digits")
    return tuple(decoded)
