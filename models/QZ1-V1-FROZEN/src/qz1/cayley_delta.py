# SPDX-License-Identifier: Apache-2.0
"""Correctness-oriented Cayley-Delta fast-memory reference kernels.

The implementation uses only the Python standard library. It deliberately
materializes the dense Cayley rotation and is not an optimized training or
inference kernel.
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


def _matrix(values: Sequence[Sequence[float]], *, name: str) -> tuple[tuple[float, ...], ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a matrix")
    rows = tuple(_vector(row, name=f"{name}[{i}]") for i, row in enumerate(values))
    if not rows:
        raise ValueError(f"{name} cannot be empty")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError(f"{name} must be rectangular")
    return rows


def _transpose(matrix: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(matrix[row][col] for row in range(len(matrix))) for col in range(len(matrix[0])))


def _matmul(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]], *, name: str
) -> tuple[tuple[float, ...], ...]:
    if len(left[0]) != len(right):
        raise ValueError(f"{name}: incompatible matrix dimensions")
    output = []
    for row in left:
        output_row = []
        for col in range(len(right[0])):
            try:
                value = math.fsum(row[k] * right[k][col] for k in range(len(right)))
            except (OverflowError, ValueError) as exc:
                raise FloatingPointError(f"{name} overflowed") from exc
            if not math.isfinite(value):
                raise FloatingPointError(f"{name} produced a non-finite value")
            output_row.append(value)
        output.append(tuple(output_row))
    return tuple(output)


def _solve(a: Sequence[Sequence[float]], rhs: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    """Solve A X = rhs with partial-pivoted Gauss-Jordan elimination."""
    n = len(a)
    if n == 0 or len(rhs) != n:
        raise ValueError("linear solve dimensions are invalid")
    rhs_width = len(rhs[0])
    if rhs_width == 0 or any(len(row) != n for row in a) or any(len(row) != rhs_width for row in rhs):
        raise ValueError("linear solve matrices must be non-empty and rectangular")

    augmented = [list(a[i]) + list(rhs[i]) for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda row: abs(augmented[row][col]))
        pivot = augmented[pivot_row][col]
        if not math.isfinite(pivot) or pivot == 0.0:
            raise FloatingPointError("Cayley linear system is numerically singular")
        if pivot_row != col:
            augmented[col], augmented[pivot_row] = augmented[pivot_row], augmented[col]

        pivot = augmented[col][col]
        for j in range(col, n + rhs_width):
            augmented[col][j] /= pivot

        for row in range(n):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor == 0.0:
                continue
            for j in range(col, n + rhs_width):
                augmented[row][j] -= factor * augmented[col][j]

        if any(not math.isfinite(value) for row in augmented for value in row):
            raise FloatingPointError("Cayley solve produced a non-finite intermediate")

    return tuple(tuple(augmented[i][n + j] for j in range(rhs_width)) for i in range(n))


def _unit_norm(vector: tuple[float, ...], *, name: str, tolerance: float) -> None:
    norm = math.hypot(*vector)
    if not math.isclose(norm, 1.0, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"{name} must have unit L2 norm; got {norm:.9g}")


def cayley_rotation(
    omega: Sequence[Sequence[float]], *, skew_tolerance: float = 1e-10
) -> tuple[tuple[float, ...], ...]:
    """Return Q=(I-Ω/2)(I+Ω/2)^(-1) for a real skew-symmetric Ω.

    Round-off-level asymmetry up to skew_tolerance is projected onto the
    nearest skew-symmetric matrix after validation. The result is computed
    by a linear solve, not an explicit inverse.
    """
    raw = _matrix(omega, name="omega")
    n = len(raw)
    if len(raw[0]) != n:
        raise ValueError("omega must be square")
    tolerance = _finite(skew_tolerance, name="skew_tolerance")
    if not 0.0 < tolerance <= 1.0:
        raise ValueError("skew_tolerance must be in (0, 1]")

    for i in range(n):
        for j in range(n):
            scale = max(1.0, abs(raw[i][j]), abs(raw[j][i]))
            asymmetry = abs(0.5 * raw[i][j] + 0.5 * raw[j][i])
            if asymmetry > tolerance * scale:
                raise ValueError("omega must be skew-symmetric within skew_tolerance")

    # Remove only the round-off asymmetry admitted by the check above.
    skew = tuple(
        tuple(0.5 * raw[i][j] - 0.5 * raw[j][i] for j in range(n))
        for i in range(n)
    )
    half = tuple(tuple(0.5 * value for value in row) for row in skew)
    left = tuple(
        tuple((1.0 if i == j else 0.0) - half[i][j] for j in range(n))
        for i in range(n)
    )
    right = tuple(
        tuple((1.0 if i == j else 0.0) + half[i][j] for j in range(n))
        for i in range(n)
    )

    # Q right = left; equivalently right.T Q.T = left.T.
    q_transposed = _solve(_transpose(right), _transpose(left))
    q = _transpose(q_transposed)
    if any(not math.isfinite(value) for row in q for value in row):
        raise FloatingPointError("Cayley rotation produced a non-finite value")
    return q


def cayley_delta_update(
    state: Sequence[Sequence[float]],
    key: Sequence[float],
    value: Sequence[float],
    omega: Sequence[Sequence[float]],
    *,
    alpha: float,
    beta: float,
    unit_norm_tolerance: float = 1e-5,
    skew_tolerance: float = 1e-10,
) -> tuple[tuple[float, ...], ...]:
    """Apply S' = alpha*S*Q*(I-beta*k*k.T) + beta*v*k.T.

    Shapes: state [value_dim, key_dim], key [key_dim], value [value_dim],
    omega [key_dim, key_dim]. Keys must already be unit-normalized.
    """
    matrix = _matrix(state, name="state")
    key_vector = _vector(key, name="key")
    value_vector = _vector(value, name="value")
    rotation_generator = _matrix(omega, name="omega")
    a = _finite(alpha, name="alpha")
    b = _finite(beta, name="beta")
    norm_tolerance = _finite(unit_norm_tolerance, name="unit_norm_tolerance")

    value_dim = len(matrix)
    key_dim = len(matrix[0])
    if len(key_vector) != key_dim:
        raise ValueError(f"key length must be {key_dim}")
    if len(value_vector) != value_dim:
        raise ValueError(f"value length must be {value_dim}")
    if len(rotation_generator) != key_dim or len(rotation_generator[0]) != key_dim:
        raise ValueError(f"omega must have shape [{key_dim}, {key_dim}]")
    if not 0.0 <= a <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if not 0.0 <= b <= 2.0:
        raise ValueError("beta must be in [0, 2]")
    if not 0.0 < norm_tolerance <= 1.0:
        raise ValueError("unit_norm_tolerance must be in (0, 1]")
    _unit_norm(key_vector, name="key", tolerance=norm_tolerance)

    rotation = cayley_rotation(rotation_generator, skew_tolerance=skew_tolerance)
    transported = _matmul(matrix, rotation, name="state rotation")
    projected = tuple(
        math.fsum(transported[row][col] * key_vector[col] for col in range(key_dim))
        for row in range(value_dim)
    )

    updated = tuple(
        tuple(
            a * (transported[row][col] - b * projected[row] * key_vector[col])
            + b * value_vector[row] * key_vector[col]
            for col in range(key_dim)
        )
        for row in range(value_dim)
    )
    if any(not math.isfinite(item) for row in updated for item in row):
        raise FloatingPointError("Cayley-Delta update produced a non-finite state")
    return updated
