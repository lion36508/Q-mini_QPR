# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.dendritic import TwoCompartmentPyramidalDendrite


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class DendriticOperatorTests(unittest.TestCase):
    def make_module(self, **kwargs):
        options = {"input_dim": 12, "context_dim": 8, "hidden_dim": 16,
                   "output_dim": 10, "top_k": 4}
        options.update(kwargs)
        return TwoCompartmentPyramidalDendrite(**options)

    def test_shapes_topk_sparsity_and_ranges(self):
        torch.manual_seed(810)
        module = self.make_module(debug_checks=True)
        output = module(torch.randn(2, 5, 12), torch.randn(2, 5, 8), return_details=True)
        self.assertEqual(tuple(output.output.shape), (2, 5, 10))
        self.assertEqual(tuple(output.basal.shape), (2, 5, 16))
        self.assertEqual(tuple(output.apical.shape), (2, 5, 16))
        self.assertEqual(tuple(output.calcium_gate.shape), (2, 5, 16))
        self.assertTrue(bool(((output.calcium_gate > 0) & (output.calcium_gate < 1)).all()))
        self.assertLessEqual(int(output.active_mask.sum(dim=-1).max()), 4)
        self.assertGreaterEqual(int((output.sparse_activity == 0).sum(dim=-1).min()), 12)

    def test_nonpositive_basal_channels_are_silent(self):
        module = self.make_module()
        with torch.no_grad():
            module.basal_projection.weight.zero_()
            module.basal_projection.bias = None
        result = module(torch.randn(2, 3, 12), torch.randn(2, 3, 8), return_details=True)
        self.assertTrue(torch.equal(result.dense_activity, torch.zeros_like(result.dense_activity)))
        self.assertTrue(torch.equal(result.sparse_activity, torch.zeros_like(result.sparse_activity)))

    def test_topk_straight_through_gradients(self):
        module = self.make_module()
        x = torch.randn(2, 3, 12, requires_grad=True)
        c = torch.randn(2, 3, 8, requires_grad=True)
        module(x, c).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(c.grad).all())
        self.assertTrue(torch.isfinite(module.basal_projection.weight.grad).all())
        self.assertTrue(torch.isfinite(module.apical_projection.weight.grad).all())

    def test_half_precision_inputs_and_parameters(self):
        module = self.make_module().half()
        out = module(torch.randn(2, 3, 12, dtype=torch.float16), torch.randn(2, 3, 8, dtype=torch.float16))
        self.assertEqual(out.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out).all())

    def test_rejects_invalid_shapes_and_topk(self):
        with self.assertRaises(ValueError):
            self.make_module(top_k=17)
        module = self.make_module()
        with self.assertRaises(ValueError):
            module(torch.randn(2, 3, 11), torch.randn(2, 3, 8))
        with self.assertRaises(ValueError):
            module(torch.randn(2, 3, 12), torch.randn(2, 4, 8))


if __name__ == "__main__":
    unittest.main()
