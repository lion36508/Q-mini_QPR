# SPDX-License-Identifier: Apache-2.0
from itertools import product
import math
import unittest

from qz1_v2.quantization import (
    CODEBOOK,
    QuantizedTensor,
    VersionedQuantizedTensor,
    dequantize_groupwise_v2,
    quantize_groupwise_v2,
    dequantize_groupwise,
    pack_base5,
    quantize_groupwise,
    quantize_symbol,
    unpack_base5,
    CODEBOOK_ID_V2,
    decode_csd_scale,
    encode_csd_scale,
    pack_scale6bit,
    quantize_symbol_v2,
    unpack_scale6bit,
)


class QuantizeSymbolTests(unittest.TestCase):
    def test_codebook_order_and_boundaries(self):
        self.assertEqual(CODEBOOK, (-1.5, -0.5, 0.0, 0.5, 1.5))
        cases = {
            -2.0: 0,
            -1.0: 1,
            -0.2500001: 1,
            -0.25: 2,
            0.0: 2,
            0.25: 2,
            0.2500001: 3,
            1.0: 3,
            1.0000001: 4,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(quantize_symbol(value), expected)

    def test_rejects_non_finite_and_non_numeric(self):
        for value in (math.nan, math.inf, -math.inf, 10**10000):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    quantize_symbol(value)
        for value in (True, "0.5", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    quantize_symbol(value)


class QuantizeSymbolV2Tests(unittest.TestCase):
    def test_versioned_tie_policy_and_v1_compatibility(self):
        self.assertEqual(CODEBOOK_ID_V2, "qz1-five-level-v2")
        cases = {
            -1.000001: 0,
            -1.0: 0,
            -0.999999: 1,
            -0.25: 1,
            -0.249999: 2,
            0.25: 2,
            0.250001: 3,
            1.0: 3,
            1.000001: 4,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(quantize_symbol_v2(value), expected)
        # Version 1 has a different exact -1.0 tie; keep it unchanged.
        self.assertEqual(quantize_symbol(-1.0), 1)
        self.assertEqual(quantize_symbol_v2(-1.0), 0)

    def test_v2_rejects_nonfinite_and_non_numeric(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                quantize_symbol_v2(value)
        for value in (True, "0.5", None):
            with self.assertRaises(TypeError):
                quantize_symbol_v2(value)


class CSDScaleTests(unittest.TestCase):
    def test_all_64_codes_decode_and_round_trip_through_bitstream(self):
        codes = tuple(range(64))
        decoded_scales = tuple(decode_csd_scale(code) for code in codes)
        self.assertEqual(len(decoded_scales), 64)
        self.assertTrue(all(math.isfinite(scale) and scale > 0 for scale in decoded_scales))
        self.assertEqual(min(decoded_scales), 2.0 ** -12)
        self.assertEqual(max(decoded_scales), 14.0)
        for count in (1, 2, 3, 4, 5, 17, 65):
            original = tuple((index * 17 + 9) % 64 for index in range(count))
            packed = pack_scale6bit(original)
            self.assertEqual(len(packed), ((count + 3) // 4) * 3)
            self.assertEqual(unpack_scale6bit(packed, count), original)

    def test_scale_encode_thresholds_and_exponent_edges(self):
        # Exact powers of two map to mantissa 1.0.
        for exponent in range(-12, 4):
            scale = 2.0 ** exponent
            code = encode_csd_scale(scale)
            self.assertAlmostEqual(decode_csd_scale(code), scale, places=15)
        # Midpoint thresholds use the explicitly specified lower/higher bins.
        base = 1.0
        e = -1
        for ratio, expected_mantissa in (
            (1.117999, 1.0),
            (1.1180, 1.25),
            (1.369299, 1.25),
            (1.3693, 1.5),
            (1.620199, 1.5),
            (1.6202, 1.75),
        ):
            actual = decode_csd_scale(encode_csd_scale(base * ratio * (2.0 ** e)))
            self.assertAlmostEqual(actual, expected_mantissa * (2.0 ** e), places=12)

    def test_high_end_representation_saturates_explicitly_at_14(self):
        self.assertEqual(decode_csd_scale(encode_csd_scale(14.0)), 14.0)
        self.assertEqual(decode_csd_scale(encode_csd_scale(16.0)), 14.0)
        self.assertEqual(decode_csd_scale(encode_csd_scale(100.0)), 14.0)
        self.assertEqual(decode_csd_scale(encode_csd_scale(2.0 ** -20)), 2.0 ** -12)

    def test_scale_encode_rejects_invalid_values(self):
        for value in (0.0, -1.0, math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                encode_csd_scale(value)
        for code in (-1, 64):
            with self.subTest(code=code), self.assertRaises(ValueError):
                decode_csd_scale(code)
        with self.assertRaises(TypeError):
            decode_csd_scale(True)

    def test_scale_packer_rejects_noncanonical_padding_and_bad_lengths(self):
        with self.assertRaises(ValueError):
            unpack_scale6bit(b"\x00\x00\x01", 1)
        with self.assertRaises(ValueError):
            unpack_scale6bit(b"\x00\x00", 1)
        with self.assertRaises(ValueError):
            unpack_scale6bit(b"", -1)
        with self.assertRaises(ValueError):
            pack_scale6bit((64,))
        with self.assertRaises(TypeError):
            pack_scale6bit((True,))


class GroupwiseQuantizationTests(unittest.TestCase):
    def test_round_trip_preserves_length_and_groups(self):
        source = tuple((index - 17) / 7 for index in range(137))
        quantized = quantize_groupwise(source)
        restored = dequantize_groupwise(quantized)
        self.assertEqual(len(restored), len(source))
        self.assertEqual(len(quantized.scales), 3)
        self.assertTrue(all(math.isfinite(value) for value in restored))
        self.assertTrue(all(scale > 0 for scale in quantized.scales))

    def test_zero_group_uses_minimum_scale_and_zero_codes(self):
        result = quantize_groupwise([0.0] * 65)
        self.assertEqual(result.scales, (1e-8, 1e-8))
        self.assertEqual(set(result.codes), {2})
        self.assertEqual(dequantize_groupwise(result), (0.0,) * 65)

    def test_large_finite_values_do_not_overflow_mean_scale(self):
        result = quantize_groupwise([1e308, -1e308])
        self.assertTrue(math.isfinite(result.scales[0]))
        self.assertAlmostEqual(result.scales[0] / 1e308, 1.4, places=12)
        self.assertEqual(result.codes, (3, 1))

    def test_empty_input_is_valid(self):
        result = quantize_groupwise([])
        self.assertEqual(result.codes, ())
        self.assertEqual(result.scales, ())
        self.assertEqual(dequantize_groupwise(result), ())

    def test_rejects_invalid_options_and_values(self):
        for kwargs in (
            {"group_size": 0},
            {"group_size": True},
            {"scale_multiplier": 0},
            {"min_scale": -1},
            {"min_scale": math.inf},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    quantize_groupwise([1.0], **kwargs)
        for values in ([math.nan], [math.inf], [True], ["1.0"]):
            with self.subTest(values=values):
                with self.assertRaises((TypeError, ValueError)):
                    quantize_groupwise(values)

    def test_quantized_tensor_rejects_inconsistent_metadata(self):
        with self.assertRaises(ValueError):
            QuantizedTensor(codes=(0, 1), scales=(1.0,), original_length=3)
        with self.assertRaises(ValueError):
            QuantizedTensor(codes=(5,), scales=(1.0,), original_length=1)



class VersionedGroupwiseV2Tests(unittest.TestCase):
    def test_v2_groupwise_uses_v2_ties_and_stores_codebook_identity(self):
        result = quantize_groupwise_v2(
            [-1.0, -0.25, 0.25, 1.0], scale_multiplier=1.6
        )
        self.assertEqual(result.codebook_id, "qz1-five-level-v2")
        self.assertEqual(result.codes, (0, 1, 2, 3))
        self.assertEqual(len(dequantize_groupwise_v2(result)), 4)

    def test_v2_payload_rejects_wrong_codebook_identity(self):
        with self.assertRaises(ValueError):
            VersionedQuantizedTensor(
                codes=(0,), scales=(1.0,), original_length=1,
                codebook_id="some-other-codebook",
            )

    def test_v1_and_v2_tie_behavior_remain_distinct(self):
        old = quantize_symbol(-1.0)
        new = quantize_symbol_v2(-1.0)
        self.assertEqual(old, 1)
        self.assertEqual(new, 0)


class Base5PackingTests(unittest.TestCase):
    def test_all_symbol_triplets_round_trip_exhaustively(self):
        for triplet in product(range(5), repeat=3):
            packed = pack_base5(triplet)
            self.assertEqual(len(packed), 1)
            self.assertEqual(unpack_base5(packed, 3), triplet)

    def test_partial_triplets_round_trip(self):
        for count in range(10):
            original = tuple((index * 3) % 5 for index in range(count))
            self.assertEqual(unpack_base5(pack_base5(original), count), original)

    def test_reciprocal_decoder_exhaustively_covers_all_canonical_bytes(self):
        for packed in range(125):
            expected = (packed % 5, (packed // 5) % 5, packed // 25)
            self.assertEqual(unpack_base5(bytes([packed]), 3), expected)

    def test_rejects_bad_symbols_bytes_and_lengths(self):
        for symbols in ((-1,), (5,), (True,), ("1",)):
            with self.subTest(symbols=symbols):
                with self.assertRaises((TypeError, ValueError)):
                    pack_base5(symbols)
        with self.assertRaises(ValueError):
            unpack_base5(bytes([125]), 3)
        with self.assertRaises(ValueError):
            unpack_base5(bytes([26]), 2)
        with self.assertRaises(ValueError):
            unpack_base5(bytes([1, 2]), 1)
        with self.assertRaises(ValueError):
            unpack_base5(b"", -1)


if __name__ == "__main__":
    unittest.main()
