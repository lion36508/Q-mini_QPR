# SPDX-License-Identifier: Apache-2.0
"""V2-owned five-symbol quantization, CSD6 scales and base-5 packing references.

The codebook and threshold convention follow the QZ1 design specification.
The byte mapping is a new reference format; it is NOT claimed compatible
with any historical .qma archive.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

CODEBOOK: tuple[float, ...] = (-1.5, -0.5, 0.0, 0.5, 1.5)
CODEBOOK_ID = "qz1-v2-five-level-v1"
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


# Version 2 uses the tie convention explicitly required by Issue #4.
# Keep version 1 unchanged: old quantized checkpoints may depend on its ties.
CODEBOOK_ID_V2 = "qz1-five-level-v2"
CSD_SCALE_MIN = 2.0 ** -12
CSD_SCALE_MAX = 16.0
CSD_EXPONENT_MIN = -12
CSD_EXPONENT_MAX = 3
CSD_MANTISSAS: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75)


def quantize_symbol_v2(value: float) -> int:
    """Version-2 threshold map with new tie ownership.

    code 0: u <= -1.0
    code 1: -1.0 < u <= -0.25
    code 2: -0.25 < u <= +0.25
    code 3: +0.25 < u <= +1.0
    code 4: u > +1.0

    This deliberately does not change quantize_symbol (the v1 API).
    """
    u = _finite_real(value, name="value")
    if u <= -1.0:
        return 0
    if u <= -0.25:
        return 1
    if u <= 0.25:
        return 2
    if u <= 1.0:
        return 3
    return 4


def encode_csd_scale(scale: float) -> int:
    """Encode a positive scale using Issue #4's six-bit dyadic/CSD format.

    The scale is first clamped to [2^-12, 16]. The representable maximum is
    1.75 * 2^3 = 14; values above 14 saturate to that maximum. The return
    value packs (exponent + 12) in the upper four bits and mantissa code in
    the lower two bits.
    """
    value = _finite_real(scale, name="scale")
    if value <= 0.0:
        raise ValueError("scale must be positive")
    value = min(max(value, CSD_SCALE_MIN), CSD_SCALE_MAX)
    value = min(value, CSD_MANTISSAS[3] * (2.0 ** CSD_EXPONENT_MAX))

    exponent = math.floor(math.log2(value))
    exponent = min(max(exponent, CSD_EXPONENT_MIN), CSD_EXPONENT_MAX)
    ratio = value / (2.0 ** exponent)

    if ratio >= 1.8708 and exponent < CSD_EXPONENT_MAX:
        exponent += 1
        mantissa_code = 0
    elif ratio < 1.1180:
        mantissa_code = 0
    elif ratio < 1.3693:
        mantissa_code = 1
    elif ratio < 1.6202:
        mantissa_code = 2
    else:
        mantissa_code = 3

    return ((exponent - CSD_EXPONENT_MIN) << 2) | mantissa_code


def decode_csd_scale(code: int) -> float:
    """Decode one six-bit CSD scale code to its exact dyadic float value."""
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError("scale code must be an integer")
    if not 0 <= code <= 63:
        raise ValueError("scale code must be in [0, 63]")
    exponent = (code >> 2) + CSD_EXPONENT_MIN
    mantissa_code = code & 0x03
    return CSD_MANTISSAS[mantissa_code] * (2.0 ** exponent)


def pack_scale6bit(scale_codes: Iterable[int]) -> bytes:
    """Pack four six-bit scale codes into three bytes (MSB-first).

    A final partial quartet is padded with code zero. The original number of
    scales must be stored externally so the decoder can validate padding.
    """
    codes: list[int] = []
    for index, code in enumerate(scale_codes):
        if isinstance(code, bool) or not isinstance(code, int):
            raise TypeError(f"scale_codes[{index}] must be an integer")
        if not 0 <= code <= 63:
            raise ValueError(f"scale_codes[{index}] must be in [0, 63]")
        codes.append(code)

    packed = bytearray()
    for start in range(0, len(codes), 4):
        quartet = codes[start:start + 4]
        quartet.extend([0] * (4 - len(quartet)))
        s0, s1, s2, s3 = quartet
        packed.extend((
            (s0 << 2) | (s1 >> 4),
            ((s1 & 0x0F) << 4) | (s2 >> 2),
            ((s2 & 0x03) << 6) | s3,
        ))
    return bytes(packed)


def unpack_scale6bit(payload: bytes | bytearray | memoryview, scale_count: int) -> tuple[int, ...]:
    """Decode canonical six-bit scales and reject non-zero final padding."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes, bytearray, or memoryview")
    if isinstance(scale_count, bool) or not isinstance(scale_count, int):
        raise TypeError("scale_count must be an integer")
    if scale_count < 0:
        raise ValueError("scale_count cannot be negative")
    raw = bytes(payload)
    expected_bytes = ((scale_count + 3) // 4) * 3
    if len(raw) != expected_bytes:
        raise ValueError(
            f"payload length mismatch: expected {expected_bytes} bytes, got {len(raw)}"
        )

    decoded: list[int] = []
    for offset in range(0, len(raw), 3):
        b0, b1, b2 = raw[offset:offset + 3]
        decoded.extend((
            (b0 >> 2) & 0x3F,
            ((b0 & 0x03) << 4) | (b1 >> 4),
            ((b1 & 0x0F) << 2) | (b2 >> 6),
            b2 & 0x3F,
        ))
    if any(decoded[scale_count:]):
        raise ValueError("payload has non-zero padding scale codes")
    return tuple(decoded[:scale_count])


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


@dataclass(frozen=True, slots=True)
class VersionedQuantizedTensor:
    """Versioned quantized payload with an explicit five-symbol codebook ID."""

    codes: tuple[int, ...]
    scales: tuple[float, ...]
    original_length: int
    codebook_id: str = CODEBOOK_ID_V2
    group_size: int = DEFAULT_GROUP_SIZE
    scale_multiplier: float = DEFAULT_SCALE_MULTIPLIER
    min_scale: float = DEFAULT_MIN_SCALE

    def __post_init__(self) -> None:
        if self.codebook_id != CODEBOOK_ID_V2:
            raise ValueError("unsupported codebook_id for VersionedQuantizedTensor")
        validated = QuantizedTensor(
            codes=tuple(self.codes),
            scales=tuple(self.scales),
            original_length=self.original_length,
            group_size=self.group_size,
            scale_multiplier=self.scale_multiplier,
            min_scale=self.min_scale,
        )
        object.__setattr__(self, "codes", validated.codes)
        object.__setattr__(self, "scales", validated.scales)


def quantize_groupwise_v2(
    values: Sequence[float] | Iterable[float],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_multiplier: float = DEFAULT_SCALE_MULTIPLIER,
    min_scale: float = DEFAULT_MIN_SCALE,
) -> VersionedQuantizedTensor:
    """Quantize consecutive groups using the V2 tie policy and explicit ID."""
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
        group = materialized[start:start + size]
        peak = max(abs(value) for value in group)
        mean_abs = (
            0.0
            if peak == 0.0
            else peak * (math.fsum(abs(value) / peak for value in group) / len(group))
        )
        scale = max(minimum, multiplier * mean_abs)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("computed quantization scale is invalid")
        scales.append(scale)
        codes.extend(quantize_symbol_v2(value / scale) for value in group)

    return VersionedQuantizedTensor(
        codes=tuple(codes),
        scales=tuple(scales),
        original_length=len(materialized),
        codebook_id=CODEBOOK_ID_V2,
        group_size=size,
        scale_multiplier=multiplier,
        min_scale=minimum,
    )


def dequantize_groupwise_v2(
    quantized: VersionedQuantizedTensor,
) -> tuple[float, ...]:
    """Decode only the explicit V2 codebook payload."""
    if not isinstance(quantized, VersionedQuantizedTensor):
        raise TypeError("quantized must be a VersionedQuantizedTensor")
    if quantized.codebook_id != CODEBOOK_ID_V2:
        raise ValueError("unsupported V2 codebook identifier")
    output: list[float] = []
    for index, code in enumerate(quantized.codes):
        scale = quantized.scales[index // quantized.group_size]
        value = scale * CODEBOOK[code]
        if not math.isfinite(value):
            raise ValueError(f"reconstructed value at index {index} is not finite")
        output.append(value)
    return tuple(output)


__all__ = [
    "CODEBOOK", "CODEBOOK_ID", "CODEBOOK_ID_V2", "DEFAULT_GROUP_SIZE",
    "DEFAULT_SCALE_MULTIPLIER", "DEFAULT_MIN_SCALE", "QuantizedTensor",
    "VersionedQuantizedTensor", "quantize_symbol", "quantize_symbol_v2",
    "quantize_groupwise", "quantize_groupwise_v2", "dequantize_groupwise",
    "dequantize_groupwise_v2", "encode_csd_scale", "decode_csd_scale",
    "pack_scale6bit", "unpack_scale6bit", "pack_base5", "unpack_base5",
]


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
