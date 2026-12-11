# SPDX-License-Identifier: Apache-2.0
import math
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    # PR #30 is intentionally stacked on PR #29, which introduces the
    # versioned CSD scale decoder imported by the trainable reference layer.
    from qz1_v2.quantization import CODEBOOK, decode_csd_scale
    from qz1_v2.torch_quantization import (
        GroupLiquidLinear,
        RMSNorm,
        liquid_alpha_schedule,
        matmul_5sym_addsub,
    )


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class LiquidAlphaScheduleTests(unittest.TestCase):
    def test_cosine_schedule_endpoints_and_hold(self):
        self.assertAlmostEqual(liquid_alpha_schedule(0, 100), 0.2)
        self.assertAlmostEqual(liquid_alpha_schedule(75, 100), 1.0)
        self.assertAlmostEqual(liquid_alpha_schedule(100, 100), 1.0)
        self.assertAlmostEqual(liquid_alpha_schedule(1000, 100), 1.0)
        self.assertAlmostEqual(
            liquid_alpha_schedule(0, 100, alpha_init=0.0, hold_frac=0.5), 0.0
        )
        self.assertAlmostEqual(
            liquid_alpha_schedule(50, 100, alpha_init=0.0, hold_frac=0.5), 1.0
        )

    def test_invalid_schedule_arguments_rejected(self):
        for args in ((-1, 100), (0, 0), (0, -1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                liquid_alpha_schedule(*args)
        with self.assertRaises(ValueError):
            liquid_alpha_schedule(0, 10, alpha_init=1.1)
        with self.assertRaises(ValueError):
            liquid_alpha_schedule(0, 10, hold_frac=0.0)


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class GroupLiquidLinearTests(unittest.TestCase):
    def test_alpha_zero_is_full_precision_and_alpha_one_is_hard_quantized(self):
        torch.manual_seed(501)
        layer = GroupLiquidLinear(7, 3, bias=True, group_size=4, use_csd_scale=False)
        x = torch.randn(2, 5, 7)
        out_fp = layer(x, alpha=0.0)
        expected_fp = torch.nn.functional.linear(x, layer.weight, layer.bias)
        torch.testing.assert_close(out_fp, expected_fp, atol=1e-7, rtol=1e-7)

        codes, scales, quantized, in_range, _ = layer._quantized_components()
        out_hard = layer(x, alpha=1.0)
        expected_hard = torch.nn.functional.linear(x, quantized, layer.bias)
        torch.testing.assert_close(out_hard, expected_hard, atol=1e-6, rtol=1e-6)
        self.assertEqual(tuple(codes.shape), (3, 2, 4))
        self.assertEqual(tuple(scales.shape), (3, 2))
        self.assertEqual(tuple(quantized.shape), (3, 7))
        self.assertEqual(tuple(in_range.shape), (3, 7))

    def test_backward_matches_declared_ste_in_and_out_of_range(self):
        layer = GroupLiquidLinear(2, 1, bias=False, group_size=2, use_csd_scale=False)
        with torch.no_grad():
            # The Lloyd scale fit for this skewed group yields max(|w/s|)>1.5,
            # while the second element remains inside the STE pass-through zone.
            layer.weight.copy_(torch.tensor([[10.0, -3.0]]))
        x = torch.ones(1, 2)
        result = layer(x, alpha=1.0)
        result.sum().backward()
        _, _, _, in_range, _ = layer._quantized_components()
        self.assertFalse(bool(in_range[0, 0]))
        self.assertTrue(bool(in_range[0, 1]))
        self.assertEqual(float(layer.weight.grad[0, 0]), 0.0)
        self.assertGreater(abs(float(layer.weight.grad[0, 1])), 0.0)

    def test_intermediate_alpha_interpolates_and_has_finite_gradients(self):
        torch.manual_seed(502)
        layer = GroupLiquidLinear(9, 4, bias=True, group_size=4, use_csd_scale=False)
        x = torch.randn(3, 9, requires_grad=True)
        alpha = torch.tensor(0.45, requires_grad=True)
        output = layer(x, alpha=alpha)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertIsNotNone(alpha.grad)
        self.assertTrue(torch.isfinite(alpha.grad))

    def test_csd_export_has_canonical_q5_and_scale_bitstreams(self):
        torch.manual_seed(503)
        layer = GroupLiquidLinear(65, 2, bias=False, group_size=64, use_csd_scale=True)
        exported = layer.export_packed_components()
        self.assertEqual(exported["format"], "qz1-q5-v2-csd6")
        self.assertEqual(exported["codebook_id"], "qz1-five-level-v2")
        self.assertEqual(exported["shape"], (2, 65))
        self.assertEqual(exported["padded_shape"], (2, 128))
        self.assertEqual(exported["n_elems"], 256)
        self.assertEqual(len(exported["weight_bytes"]), (256 + 2) // 3)
        self.assertEqual(len(exported["scale_bytes"]), 3)
        self.assertTrue(all(0 <= code <= 4 for code in exported["codes"]))
        self.assertTrue(all(0 <= code <= 63 for code in exported["scale_codes"]))
        self.assertTrue(all(math.isfinite(s) and s > 0 for s in exported["scales"]))

    def test_dampening_loss_is_finite_positive_and_differentiable(self):
        torch.manual_seed(504)
        layer = GroupLiquidLinear(11, 3, bias=False, group_size=4, use_csd_scale=False)
        with torch.no_grad():
            layer.weight.mul_(3.0)
        loss = layer.oscillation_dampening_loss(0.7)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_rejects_bad_alpha_and_bad_input_shape(self):
        layer = GroupLiquidLinear(4, 2, group_size=4)
        with self.assertRaises(ValueError):
            layer(torch.randn(1, 4), alpha=1.1)
        with self.assertRaises(ValueError):
            layer(torch.randn(1, 5))
        with self.assertRaises(TypeError):
            layer(torch.ones(1, 4, dtype=torch.long))


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class RMSNormTests(unittest.TestCase):
    def test_float32_and_bfloat16_forward_backward(self):
        norm = RMSNorm(8)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(3, 5, 8, dtype=dtype, requires_grad=True)
            output = norm(x)
            self.assertEqual(output.dtype, dtype)
            self.assertTrue(torch.isfinite(output).all())
            output.float().square().mean().backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            norm.weight.grad = None

    def test_zero_vector_is_finite(self):
        norm = RMSNorm(4)
        self.assertTrue(torch.isfinite(norm(torch.zeros(2, 4))).all())


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class AddSubReferenceTests(unittest.TestCase):
    def test_matches_linear_using_same_dequantized_q5_csd_weights(self):
        torch.manual_seed(505)
        in_features, out_features, group_size = 7, 3, 4
        layer = GroupLiquidLinear(
            in_features, out_features, bias=True,
            group_size=group_size, use_csd_scale=True,
        )
        exported = layer.export_packed_components()
        codes, scales, _, _, scale_codes = layer._quantized_components()
        x = torch.randn(2, 5, in_features)
        actual = matmul_5sym_addsub(
            x,
            codes.to(dtype=torch.int16),
            scale_codes.to(dtype=torch.int16),
            in_features=in_features,
            group_size=group_size,
            bias=layer.bias,
        )
        codebook = torch.tensor(CODEBOOK, dtype=torch.float32)
        weights = codebook[codes] * scales.unsqueeze(-1)
        dequantized = weights.reshape(out_features, -1)[:, :in_features]
        expected = torch.nn.functional.linear(x, dequantized, layer.bias)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_preserves_input_dtype_and_supports_gradients(self):
        torch.manual_seed(506)
        layer = GroupLiquidLinear(8, 4, group_size=4, use_csd_scale=True)
        exported = layer.export_packed_components()
        codes, _, _, _, scale_codes = layer._quantized_components()
        x = torch.randn(2, 8, requires_grad=True)
        result = matmul_5sym_addsub(
            x, codes.to(torch.long), scale_codes.to(torch.long),
            in_features=8, group_size=4
        )
        self.assertEqual(result.dtype, x.dtype)
        result.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_rejects_wrong_code_and_scale_shapes(self):
        with self.assertRaises(ValueError):
            matmul_5sym_addsub(
                torch.randn(2, 5), torch.zeros(3, 1, 4, dtype=torch.long),
                torch.zeros(3, 2, dtype=torch.long), in_features=5, group_size=4
            )
        with self.assertRaises(ValueError):
            matmul_5sym_addsub(
                torch.randn(2, 5), torch.zeros(3, 2, 4, dtype=torch.long),
                torch.zeros(3, 1, dtype=torch.long), in_features=5, group_size=4
            )
        with self.assertRaises(ValueError):
            matmul_5sym_addsub(
                torch.randn(2, 5), torch.zeros(3, 2, 4, dtype=torch.long),
                torch.full((3, 2), 64, dtype=torch.long), in_features=5, group_size=4
            )


if __name__ == "__main__":
    unittest.main()
