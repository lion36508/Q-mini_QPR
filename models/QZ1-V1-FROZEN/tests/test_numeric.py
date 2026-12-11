# SPDX-License-Identifier: Apache-2.0
import unittest
from fractions import Fraction

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

from qz1.exact_number import ExactNumberRecord, encode_exact_number

if torch is not None:
    from qz1.numeric import ExactNumberEncoder


class ExactNumberRecordTests(unittest.TestCase):
    def test_integer_and_rational_encoding_is_canonical(self):
        integer = encode_exact_number(-172)
        rational = encode_exact_number(Fraction(-172, 45))
        zero = encode_exact_number(0)
        self.assertEqual(integer.sign, -1)
        self.assertEqual(integer.numerator_digits, (1, 7, 2))
        self.assertEqual(integer.denominator_digits, (1,))
        self.assertEqual(rational.numerator_digits, (1, 7, 2))
        self.assertEqual(rational.denominator_digits, (4, 5))
        self.assertEqual(zero.sign, 0)
        self.assertEqual(zero.numerator_digits, (0,))

    def test_float_bool_and_oversized_values_are_rejected(self):
        for value in (1.5, True):
            with self.assertRaises(TypeError):
                encode_exact_number(value)
        with self.assertRaises(ValueError):
            encode_exact_number(10**20, max_digits=10)

    def test_record_invariants_are_checked(self):
        with self.assertRaises(ValueError):
            ExactNumberRecord(sign=0, numerator_digits=(1,), denominator_digits=(1,))
        with self.assertRaises(ValueError):
            ExactNumberRecord(sign=1, numerator_digits=(1,), denominator_digits=(0,))
        with self.assertRaises(TypeError):
            ExactNumberRecord(sign=True, numerator_digits=(1,), denominator_digits=(1,))


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class ExactNumberEncoderTests(unittest.TestCase):
    def test_encoder_output_shape_and_gradients(self):
        torch.manual_seed(81)
        encoder = ExactNumberEncoder(model_dim=24, max_digits=16)
        features = encoder([172, Fraction(172, 45), -172, 0])
        self.assertEqual(tuple(features.shape), (4, 24))
        self.assertTrue(bool(torch.isfinite(features).all()))
        self.assertGreater(float((features[0] - features[1]).abs().sum()), 0.0)
        features.square().mean().backward()
        self.assertIsNotNone(encoder.digit_embedding.weight.grad)
        self.assertTrue(bool(torch.isfinite(encoder.digit_embedding.weight.grad).all()))

    def test_encoder_rejects_values_outside_digit_budget(self):
        encoder = ExactNumberEncoder(model_dim=8, max_digits=3)
        with self.assertRaises(ValueError):
            encoder([1234])


if __name__ == "__main__":
    unittest.main()
