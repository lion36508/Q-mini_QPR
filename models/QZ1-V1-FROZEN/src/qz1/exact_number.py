# SPDX-License-Identifier: Apache-2.0
"""Pure-standard-library canonical encoding for exact integer/rational values."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Union

ExactNumber = Union[int, Fraction]


@dataclass(frozen=True)
class ExactNumberRecord:
    """Canonical decimal-digit representation of an exact rational number."""

    sign: int
    numerator_digits: tuple[int, ...]
    denominator_digits: tuple[int, ...]

    def __post_init__(self) -> None:
        if isinstance(self.sign, bool) or not isinstance(self.sign, int):
            raise TypeError("sign must be an integer")
        if self.sign not in (-1, 0, 1):
            raise ValueError("sign must be -1, 0, or 1")
        if not isinstance(self.numerator_digits, tuple) or not isinstance(
            self.denominator_digits, tuple
        ):
            raise TypeError("digit sequences must be tuples")
        if not self.numerator_digits or not self.denominator_digits:
            raise ValueError("numerator and denominator digit sequences cannot be empty")
        for digit in self.numerator_digits + self.denominator_digits:
            if isinstance(digit, bool) or not isinstance(digit, int) or not 0 <= digit <= 9:
                raise ValueError("digits must be integers in [0, 9]")
        if self.denominator_digits == (0,):
            raise ValueError("denominator cannot be zero")
        if self.sign == 0 and self.numerator_digits != (0,):
            raise ValueError("zero sign requires a zero numerator")
        if self.sign != 0 and self.numerator_digits == (0,):
            raise ValueError("non-zero sign requires a non-zero numerator")


def _digits(value: int) -> tuple[int, ...]:
    return tuple(int(character) for character in str(value))


def encode_exact_number(
    value: ExactNumber,
    *,
    max_digits: int = 128,
) -> ExactNumberRecord:
    """Encode an exact integer or Fraction without converting through float."""
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError("numeric encoder accepts int or fractions.Fraction; floats/bools are forbidden")
    if isinstance(max_digits, bool) or not isinstance(max_digits, int) or max_digits <= 0:
        raise ValueError("max_digits must be a positive integer")

    rational = value if isinstance(value, Fraction) else Fraction(value, 1)
    if rational == 0:
        numerator_digits = (0,)
        sign = 0
    else:
        numerator_digits = _digits(abs(rational.numerator))
        sign = -1 if rational.numerator < 0 else 1
    denominator_digits = _digits(rational.denominator)
    if len(numerator_digits) > max_digits or len(denominator_digits) > max_digits:
        raise ValueError(f"exact number exceeds the {max_digits}-digit encoder limit")
    return ExactNumberRecord(sign, numerator_digits, denominator_digits)
