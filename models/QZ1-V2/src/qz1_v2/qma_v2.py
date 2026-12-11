# SPDX-License-Identifier: Apache-2.0
"""Strict QMA6 V2 container: little-endian JSON header, CRC32 and optional zlib.

No pickle, import hooks or dynamic Python object deserialization are used.
"""
from __future__ import annotations

import binascii
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Mapping
import zlib

import torch

from .quantization import (
    CODEBOOK, decode_csd_scale, encode_csd_scale, pack_base5, pack_scale6bit,
    quantize_symbol_v2, unpack_base5, unpack_scale6bit,
)

QMA6_MAGIC = b"QMA6"
QMA6_FORMAT = "qmini-ldl-5sym-v2"
DEFAULT_GROUP_SIZE = 64
DEFAULT_SCALE_MULTIPLIER = 1.4
DEFAULT_MIN_SCALE = 1e-6
MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_BODY_BYTES = 512 * 1024 * 1024
MAX_TENSOR_ELEMENTS = 100_000_000
_SUPPORTED_KINDS = frozenset({"q5_g64_csd", "q5_g64_fp16", "fp16"})


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    invalid = value < 0 if allow_zero else value <= 0
    if invalid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return value


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _shape_layout(shape: tuple[int, ...], group_size: int) -> tuple[int, int, int, int]:
    if not shape:
        rows, width = 1, 1
    elif len(shape) == 1:
        rows, width = 1, shape[0]
    else:
        rows, width = math.prod(shape[:-1]), shape[-1]
    if rows <= 0 or width <= 0:
        raise ValueError("QMA6 tensors cannot contain zero-sized dimensions")
    groups_per_row = (width + group_size - 1) // group_size
    padded_width = groups_per_row * group_size
    return rows, width, padded_width, rows * groups_per_row


def _json_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        result = json.loads(encoded)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite JSON-compatible data") from exc
    if not isinstance(result, dict):
        raise TypeError(f"{name} must serialize to a JSON object")
    return result


def _fp16_pack(values: list[float], name: str) -> bytes:
    if not values:
        return b""
    try:
        payload = struct.pack("<" + "e" * len(values), *values)
    except (OverflowError, struct.error) as exc:
        raise ValueError(f"{name} is outside the finite FP16 range") from exc
    unpacked = struct.unpack("<" + "e" * len(values), payload)
    if not all(math.isfinite(item) for item in unpacked):
        raise ValueError(f"{name} overflows FP16")
    return payload


def _fp16_unpack(payload: bytes, count: int, name: str) -> tuple[float, ...]:
    if len(payload) != count * 2:
        raise ValueError(f"{name} byte length mismatch")
    if count == 0:
        return ()
    values = struct.unpack("<" + "e" * count, payload)
    if not all(math.isfinite(item) for item in values):
        raise ValueError(f"{name} contains non-finite FP16 values")
    return tuple(float(item) for item in values)


def _tensor_values(tensor: torch.Tensor, name: str) -> list[float]:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"state_dict[{name!r}] must be a torch.Tensor")
    if not torch.is_floating_point(tensor):
        raise TypeError(f"state_dict[{name!r}] must be floating point")
    if tensor.numel() <= 0:
        raise ValueError(f"state_dict[{name!r}] cannot be empty")
    if tensor.numel() > MAX_TENSOR_ELEMENTS:
        raise ValueError(f"state_dict[{name!r}] exceeds element limit")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"state_dict[{name!r}] contains NaN or Inf")
    values = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(-1).tolist()
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"state_dict[{name!r}] cannot be represented as finite float32")
    return result


def _encode_q5(
    values: list[float],
    shape: tuple[int, ...],
    *,
    scale_multiplier: float,
    min_scale: float,
    csd: bool,
) -> tuple[bytes, bytes, dict[str, int]]:
    group_size = DEFAULT_GROUP_SIZE
    rows, width, padded_width, group_count = _shape_layout(shape, group_size)
    if len(values) != rows * width:
        raise ValueError("tensor value count does not match shape")
    codes: list[int] = []
    scales_fp16: list[float] = []
    scales_csd: list[int] = []
    for row in range(rows):
        start = row * width
        padded = values[start:start + width] + [0.0] * (padded_width - width)
        for group_start in range(0, padded_width, group_size):
            group = padded[group_start:group_start + group_size]
            mean_abs = math.fsum(abs(value) for value in group) / group_size
            candidate = max(min_scale, scale_multiplier * mean_abs)
            if not math.isfinite(candidate) or candidate <= 0.0:
                raise ValueError("computed Q5 scale is invalid")
            if csd:
                scale_code = encode_csd_scale(candidate)
                scale = decode_csd_scale(scale_code)
                scales_csd.append(scale_code)
            else:
                packed = _fp16_pack([candidate], "QMA6 scale")
                scale = _fp16_unpack(packed, 1, "QMA6 scale")[0]
                if scale <= 0.0:
                    raise ValueError("FP16 scale underflowed to zero")
                scales_fp16.append(scale)
            codes.extend(quantize_symbol_v2(value / scale) for value in group)

    weight_payload = pack_base5(codes)
    scale_payload = pack_scale6bit(scales_csd) if csd else _fp16_pack(scales_fp16, "QMA6 scales")
    layout = {
        "row_count": rows,
        "row_width": width,
        "padded_width": padded_width,
        "padded_elems": rows * padded_width,
        "groups_per_row": padded_width // group_size,
        "n_groups": group_count,
    }
    return weight_payload, scale_payload, layout


def save_qma_v2(
    path: str | os.PathLike[str],
    state_dict: Mapping[str, torch.Tensor],
    config: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    tokenizer_bytes: bytes = b"",
    group_size: int = DEFAULT_GROUP_SIZE,
    use_csd_scale: bool = True,
    *,
    scale_multiplier: float = DEFAULT_SCALE_MULTIPLIER,
    min_scale: float = DEFAULT_MIN_SCALE,
) -> dict[str, Any]:
    """Save a QMA6 file; metadata.tensor_kinds can override per-tensor storage."""
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("state_dict must be a non-empty mapping")
    if _positive_int(group_size, "group_size") != DEFAULT_GROUP_SIZE:
        raise ValueError("QMA6 kinds q5_g64_* require group_size=64")
    scale_multiplier = _finite_positive(scale_multiplier, "scale_multiplier")
    min_scale = _finite_positive(min_scale, "min_scale")
    if not isinstance(use_csd_scale, bool):
        raise TypeError("use_csd_scale must be a bool")
    if not isinstance(tokenizer_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("tokenizer_bytes must be bytes-like")
    names = list(state_dict.keys())
    if any(not isinstance(name, str) or not name or "\x00" in name for name in names):
        raise ValueError("tensor names must be non-empty strings without NUL")
    if len(set(names)) != len(names):
        raise ValueError("tensor names must be unique")
    names.sort()

    config_obj = _json_object(config, "config")
    metadata_obj = _json_object({} if metadata is None else metadata, "metadata")
    tensor_kinds = metadata_obj.get("tensor_kinds", {})
    if not isinstance(tensor_kinds, dict):
        raise TypeError("metadata.tensor_kinds must be an object")
    if set(tensor_kinds) - set(names):
        raise ValueError("metadata.tensor_kinds contains unknown tensor names")

    tokenizer = bytes(tokenizer_bytes)
    body_parts = [tokenizer]
    tensor_records: list[dict[str, Any]] = []
    parameter_count = 0
    weight_bytes = 0
    scale_bytes = 0

    for name in names:
        tensor = state_dict[name]
        values = _tensor_values(tensor, name)
        shape = tuple(int(item) for item in tensor.shape)
        if any(item <= 0 for item in shape):
            raise ValueError(f"state_dict[{name!r}] has a zero-sized dimension")
        parameter_count += len(values)
        if parameter_count > MAX_TENSOR_ELEMENTS:
            raise ValueError("state_dict exceeds total parameter limit")
        kind = tensor_kinds.get(name, "q5_g64_csd" if use_csd_scale else "q5_g64_fp16")
        if kind not in _SUPPORTED_KINDS:
            raise ValueError(f"unsupported QMA6 tensor kind: {kind!r}")

        if kind == "fp16":
            weight_payload = _fp16_pack(values, f"state_dict[{name!r}]")
            scale_payload = b""
            rows = width = padded_width = padded_elems = groups_per_row = n_groups = 0
            tensor_group_size = 0
            logical_dtype = "float16"
        else:
            csd = kind == "q5_g64_csd"
            weight_payload, scale_payload, layout = _encode_q5(
                values, shape, scale_multiplier=scale_multiplier,
                min_scale=min_scale, csd=csd,
            )
            rows = layout["row_count"]
            width = layout["row_width"]
            padded_width = layout["padded_width"]
            padded_elems = layout["padded_elems"]
            groups_per_row = layout["groups_per_row"]
            n_groups = layout["n_groups"]
            tensor_group_size = DEFAULT_GROUP_SIZE
            logical_dtype = "float32"

        body_parts.extend((weight_payload, scale_payload))
        weight_bytes += len(weight_payload)
        scale_bytes += len(scale_payload)
        tensor_records.append({
            "name": name,
            "shape": list(shape),
            "n_elems": len(values),
            "kind": kind,
            "group_size": tensor_group_size,
            "n_groups": n_groups,
            "weight_byte_len": len(weight_payload),
            "scale_byte_len": len(scale_payload),
            "logical_dtype": logical_dtype,
            "row_count": rows,
            "row_width": width,
            "padded_width": padded_width,
            "padded_elems": padded_elems,
            "groups_per_row": groups_per_row,
        })

    body = b"".join(body_parts)
    if len(body) > MAX_BODY_BYTES:
        raise ValueError("QMA6 uncompressed body exceeds size limit")
    zipped = zlib.compress(body, level=9)
    compressed = len(zipped) < len(body)
    encoded_body = zipped if compressed else body
    header = {
        "format": QMA6_FORMAT,
        "config": config_obj,
        "metadata": metadata_obj,
        "compressed": compressed,
        "body_uncompressed_length": len(body),
        "tokenizer_byte_len": len(tokenizer),
        "tensors": tensor_records,
    }
    try:
        header_bytes = json.dumps(
            header, ensure_ascii=False, separators=(",", ":"),
            sort_keys=True, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("QMA6 header must be finite JSON") from exc
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ValueError("QMA6 header exceeds size limit")

    crc = binascii.crc32(body) & 0xFFFFFFFF
    archive = QMA6_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + struct.pack("<I", crc) + encoded_body
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{target.name}.", suffix=".tmp",
            dir=target.parent, delete=False,
        ) as stream:
            temporary_path = stream.name
            stream.write(archive)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, target)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass

    return {
        "format": QMA6_FORMAT,
        "path": str(target),
        "sha256": hashlib.sha256(archive).hexdigest(),
        "tensor_count": len(tensor_records),
        "parameter_count": parameter_count,
        "file_bytes": len(archive),
        "header_bytes": len(header_bytes),
        "weight_bytes": weight_bytes,
        "scale_bytes": scale_bytes,
        "tokenizer_bytes": len(tokenizer),
        "body_uncompressed_bytes": len(body),
        "body_encoded_bytes": len(encoded_body),
        "compressed": compressed,
        "bits_per_parameter_including_all_overhead": len(archive) * 8.0 / parameter_count,
        "tensors": tensor_records,
    }


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate QMA6 JSON key: {key!r}")
        result[key] = value
    return result


def _validate_header(header: Any, max_tensor_elements: int) -> tuple[list[dict[str, Any]], int, int]:
    if not isinstance(header, dict) or header.get("format") != QMA6_FORMAT:
        raise ValueError("unsupported QMA6 format identifier")
    if not isinstance(header.get("config"), dict) or not isinstance(header.get("metadata"), dict):
        raise ValueError("QMA6 config and metadata must be JSON objects")
    if not isinstance(header.get("compressed"), bool):
        raise ValueError("QMA6 compressed flag must be boolean")
    tokenizer_len = _positive_int(header.get("tokenizer_byte_len"), "tokenizer_byte_len", allow_zero=True)
    body_len = _positive_int(header.get("body_uncompressed_length"), "body_uncompressed_length", allow_zero=True)
    if body_len > MAX_BODY_BYTES:
        raise ValueError("QMA6 body length exceeds configured limit")
    records = header.get("tensors")
    if not isinstance(records, list) or not records:
        raise ValueError("QMA6 tensors must be a non-empty list")

    seen: set[str] = set()
    elements_total = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("QMA6 tensor record must be a JSON object")
        name = record.get("name")
        if not isinstance(name, str) or not name or "\x00" in name or name in seen:
            raise ValueError("QMA6 tensor names must be unique non-empty strings")
        seen.add(name)
        shape = record.get("shape")
        if not isinstance(shape, list) or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in shape
        ):
            raise ValueError("QMA6 tensor shape dimensions must be positive integers")
        n_elems = _positive_int(record.get("n_elems"), "n_elems")
        if math.prod(shape) != n_elems:
            raise ValueError("QMA6 n_elems does not match tensor shape")
        elements_total += n_elems
        if elements_total > max_tensor_elements:
            raise ValueError("QMA6 tensor element count exceeds caller limit")

        kind = record.get("kind")
        if kind not in _SUPPORTED_KINDS:
            raise ValueError(f"unsupported QMA6 tensor kind: {kind!r}")
        weight_len = _positive_int(record.get("weight_byte_len"), "weight_byte_len", allow_zero=True)
        scale_len = _positive_int(record.get("scale_byte_len"), "scale_byte_len", allow_zero=True)
        group_size = _positive_int(record.get("group_size"), "group_size", allow_zero=True)
        n_groups = _positive_int(record.get("n_groups"), "n_groups", allow_zero=True)

        if kind == "fp16":
            if weight_len != n_elems * 2 or scale_len != 0 or group_size != 0 or n_groups != 0:
                raise ValueError("QMA6 fp16 tensor metadata is inconsistent")
            if record.get("logical_dtype") != "float16":
                raise ValueError("QMA6 fp16 logical dtype is inconsistent")
        else:
            if group_size != DEFAULT_GROUP_SIZE:
                raise ValueError("QMA6 q5_g64 kind must use group_size=64")
            rows, width, padded_width, expected_groups = _shape_layout(tuple(shape), group_size)
            padded_elems = rows * padded_width
            if n_groups != expected_groups or weight_len != (padded_elems + 2) // 3:
                raise ValueError("QMA6 Q5 weight/group metadata is inconsistent")
            if (
                record.get("row_count") != rows
                or record.get("row_width") != width
                or record.get("padded_width") != padded_width
                or record.get("padded_elems") != padded_elems
                or record.get("groups_per_row") != padded_width // group_size
            ):
                raise ValueError("QMA6 Q5 row/padding metadata is inconsistent")
            expected_scale_len = ((n_groups + 3) // 4) * 3 if kind == "q5_g64_csd" else n_groups * 2
            if scale_len != expected_scale_len or record.get("logical_dtype") != "float32":
                raise ValueError("QMA6 Q5 scale/dtype metadata is inconsistent")
    return records, tokenizer_len, body_len


def load_qma_v2(
    path: str | os.PathLike[str],
    *,
    max_tensor_elements: int = MAX_TENSOR_ELEMENTS,
    max_uncompressed_bytes: int = MAX_BODY_BYTES,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], bytes]:
    """Load a QMA6 archive without unpickling or executing embedded code."""
    max_tensor_elements = _positive_int(max_tensor_elements, "max_tensor_elements")
    max_uncompressed_bytes = _positive_int(max_uncompressed_bytes, "max_uncompressed_bytes")
    target = Path(path)
    file_size = target.stat().st_size
    if file_size > MAX_BODY_BYTES + MAX_HEADER_BYTES + 12:
        raise ValueError("QMA6 archive exceeds file size limit")
    archive = target.read_bytes()
    if len(archive) < 12:
        raise ValueError("QMA6 archive is truncated")
    if archive[:4] != QMA6_MAGIC:
        raise ValueError("invalid QMA6 magic")
    header_len = struct.unpack_from("<I", archive, 4)[0]
    if header_len > MAX_HEADER_BYTES:
        raise ValueError("QMA6 header length exceeds configured limit")
    header_start, header_end = 8, 8 + header_len
    crc_end = header_end + 4
    if crc_end > len(archive):
        raise ValueError("QMA6 header/CRC is truncated")
    try:
        header = json.loads(
            archive[header_start:header_end].decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid JSON constant {value}")),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("QMA6 header is not valid UTF-8 JSON") from exc

    records, tokenizer_len, body_len = _validate_header(header, max_tensor_elements)
    if body_len > max_uncompressed_bytes:
        raise ValueError("QMA6 body exceeds caller-provided limit")
    expected_crc = struct.unpack_from("<I", archive, header_end)[0]
    encoded_body = archive[crc_end:]

    if header["compressed"]:
        decompressor = zlib.decompressobj()
        try:
            body = decompressor.decompress(encoded_body, max_uncompressed_bytes + 1)
            if len(body) > max_uncompressed_bytes or decompressor.unconsumed_tail:
                raise ValueError("QMA6 decompressed body exceeds configured limit")
            body += decompressor.flush()
        except zlib.error as exc:
            raise ValueError("QMA6 zlib body is malformed") from exc
        if len(body) > max_uncompressed_bytes:
            raise ValueError("QMA6 decompressed body exceeds configured limit")
        if not decompressor.eof or decompressor.unused_data:
            raise ValueError("QMA6 zlib body is truncated or has trailing data")
    else:
        body = encoded_body
    if len(body) != body_len:
        raise ValueError("QMA6 uncompressed body length mismatch")
    if (binascii.crc32(body) & 0xFFFFFFFF) != expected_crc:
        raise ValueError("CRC32 checksum mismatch")
    if tokenizer_len > len(body):
        raise ValueError("QMA6 tokenizer length exceeds body")

    tokenizer_bytes = body[:tokenizer_len]
    offset = tokenizer_len
    state_dict: dict[str, torch.Tensor] = {}
    for record in records:
        name = record["name"]
        shape = tuple(record["shape"])
        n_elems = record["n_elems"]
        weight_len, scale_len = record["weight_byte_len"], record["scale_byte_len"]
        weight_payload = body[offset:offset + weight_len]
        offset += weight_len
        scale_payload = body[offset:offset + scale_len]
        offset += scale_len
        if len(weight_payload) != weight_len or len(scale_payload) != scale_len:
            raise ValueError("QMA6 tensor payload is truncated")

        if record["kind"] == "fp16":
            values = _fp16_unpack(weight_payload, n_elems, f"tensor {name}")
            tensor = torch.tensor(values, dtype=torch.float16).reshape(shape)
        else:
            padded_elems = record["padded_elems"]
            codes = unpack_base5(weight_payload, padded_elems)
            if record["kind"] == "q5_g64_csd":
                scale_codes = unpack_scale6bit(scale_payload, record["n_groups"])
                scales = tuple(decode_csd_scale(code) for code in scale_codes)
            else:
                scales = _fp16_unpack(scale_payload, record["n_groups"], f"tensor {name} scales")
            rows, width = record["row_count"], record["row_width"]
            padded_width, groups_per_row = record["padded_width"], record["groups_per_row"]
            values_out: list[float] = []
            for row in range(rows):
                row_start = row * padded_width
                for index in range(width):
                    group_index = row * groups_per_row + index // DEFAULT_GROUP_SIZE
                    values_out.append(scales[group_index] * CODEBOOK[codes[row_start + index]])
                if any(code != 2 for code in codes[row_start + width:row_start + padded_width]):
                    raise ValueError("QMA6 Q5 row padding is not canonical zero")
            tensor = torch.tensor(values_out, dtype=torch.float32).reshape(shape)
            if tensor.numel() != n_elems or not bool(torch.isfinite(tensor).all()):
                raise ValueError("QMA6 reconstructed Q5 tensor is invalid")
        state_dict[name] = tensor

    if offset != len(body):
        raise ValueError("QMA6 body has unexpected trailing bytes")
    return dict(header["config"]), state_dict, tokenizer_bytes


__all__ = ["QMA6_MAGIC", "QMA6_FORMAT", "save_qma_v2", "load_qma_v2"]
