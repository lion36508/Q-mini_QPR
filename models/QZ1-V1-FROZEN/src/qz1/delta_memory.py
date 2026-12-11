# SPDX-License-Identifier: Apache-2.0
"""Sequential reference implementation of 2D gated delta memory.

This is a correctness-oriented CPU/Python oracle for later optimized kernels,
not a parallel or accelerated backend.
"""
from __future__ import annotations

import math
from typing import Sequence


def _finite(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _vector(values: Sequence[float], *, name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a numeric sequence")
    result = tuple(_finite(value, name=f"{name}[{i}]") for i, value in enumerate(values))
    if not result:
        raise ValueError(f"{name} cannot be empty")
    return result


def _matrix(values: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError("state must be a matrix")
    rows = tuple(_vector(row, name=f"state[{i}]") for i, row in enumerate(values))
    if not rows:
        raise ValueError("state cannot be empty")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("state must be rectangular")
    return rows


def _require_unit_norm(vector: tuple[float, ...], *, name: str, tolerance: float) -> None:
    norm = math.sqrt(math.fsum(value * value for value in vector))
    if not math.isclose(norm, 1.0, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"{name} must have unit L2 norm; got {norm:.9g}")


def zero_state(value_dim: int, key_dim: int) -> tuple[tuple[float, ...], ...]:
    """Create an immutable zero state with shape [value_dim, key_dim]."""
    for value, name in ((value_dim, "value_dim"), (key_dim, "key_dim")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero")
    return tuple(tuple(0.0 for _ in range(key_dim)) for _ in range(value_dim))


def delta_update(
    state: Sequence[Sequence[float]],
    key: Sequence[float],
    value: Sequence[float],
    *,
    alpha: float,
    beta: float,
    unit_norm_tolerance: float = 1e-5,
) -> tuple[tuple[float, ...], ...]:
    """Apply S' = alpha*S*(I - beta*k*k^T) + beta*v*k^T.

    Matrix shape is [value_dim, key_dim]. The key must already be unit
    normalized; implicit normalization would silently alter the recurrence.
    """
    matrix = _matrix(state)
    key_vector = _vector(key, name="key")
    value_vector = _vector(value, name="value")
    a = _finite(alpha, name="alpha")
    b = _finite(beta, name="beta")
    tolerance = _finite(unit_norm_tolerance, name="unit_norm_tolerance")

    value_dim = len(matrix)
    key_dim = len(matrix[0])
    if len(key_vector) != key_dim:
        raise ValueError(f"key length must be {key_dim}")
    if len(value_vector) != value_dim:
        raise ValueError(f"value length must be {value_dim}")
    if not 0.0 <= a <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if not 0.0 <= b <= 2.0:
        raise ValueError("beta must be in [0, 2]")
    if tolerance <= 0:
        raise ValueError("unit_norm_tolerance must be greater than zero")
    _require_unit_norm(key_vector, name="key", tolerance=tolerance)

    # Algebraically equivalent to the matrix expression; avoids explicitly
    # constructing I - beta*k*k^T and computes S@k once.
    projected = tuple(
        math.fsum(matrix[row][col] * key_vector[col] for col in range(key_dim))
        for row in range(value_dim)
    )
    updated = tuple(
        tuple(
            a * matrix[row][col]
            - a * b * projected[row] * key_vector[col]
            + b * value_vector[row] * key_vector[col]
            for col in range(key_dim)
        )
        for row in range(value_dim)
    )
    if any(not math.isfinite(item) for row in updated for item in row):
        raise FloatingPointError("delta-memory update produced a non-finite state")
    return updated


def read_memory(
    state: Sequence[Sequence[float]],
    query: Sequence[float],
    *,
    unit_norm_tolerance: float = 1e-5,
) -> tuple[float, ...]:
    """Read matrix state with y = S@q; query must be unit-normalized."""
    matrix = _matrix(state)
    query_vector = _vector(query, name="query")
    if len(query_vector) != len(matrix[0]):
        raise ValueError(f"query length must be {len(matrix[0])}")
    tolerance = _finite(unit_norm_tolerance, name="unit_norm_tolerance")
    if tolerance <= 0:
        raise ValueError("unit_norm_tolerance must be greater than zero")
    _require_unit_norm(query_vector, name="query", tolerance=tolerance)

    output = tuple(
        math.fsum(row[col] * query_vector[col] for col in range(len(query_vector)))
        for row in matrix
    )
    if any(not math.isfinite(item) for item in output):
        raise FloatingPointError("memory read produced a non-finite result")
    return output
