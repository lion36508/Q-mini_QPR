# SPDX-License-Identifier: Apache-2.0
import unittest
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch": raise
    torch = None
if torch is not None:
    from qz1.hyperbolic import DualCurvatureEmbedding, dual_semantic_score

@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class DualCurvatureEmbeddingTests(unittest.TestCase):
    def make_module(self, **kwargs):
        return DualCurvatureEmbedding(12, 5, 4, **kwargs)

    def test_output_shapes_and_hyperboloid_constraint(self):
        torch.manual_seed(71)
        module = self.make_module()
        euclidean, point = module(torch.randn(2, 7, 12))
        self.assertEqual(tuple(euclidean.shape), (2, 7, 5))
        self.assertEqual(tuple(point.shape), (2, 7, 5))
        norm = -point[..., 0].square() + point[..., 1:].square().sum(-1)
        expected = -1.0 / module.curvature.detach()
        self.assertTrue(torch.allclose(norm, expected.expand_as(norm), atol=2e-5, rtol=2e-5))
        self.assertTrue(bool((point[..., 0] > 0).all()))

    def test_origin_and_zero_tangent(self):
        module = self.make_module()
        tangent = torch.zeros(3, 4, requires_grad=True)
        point = module.expmap_origin(tangent)
        expected = torch.zeros_like(point)
        expected[..., 0] = 1.0 / torch.sqrt(module.curvature)
        self.assertTrue(torch.allclose(point, expected, atol=1e-7, rtol=1e-7))
        point.sum().backward()
        self.assertTrue(torch.isfinite(tangent.grad).all())

    def test_distance_symmetry_and_zero_diagonal(self):
        module = self.make_module()
        left, right = module.expmap_origin(torch.randn(2, 4)), module.expmap_origin(torch.randn(2, 4))
        self.assertTrue(torch.allclose(module.distance(left, right), module.distance(right, left), atol=1e-6))
        self.assertTrue(torch.equal(module.distance(left, left), torch.zeros(2)))

    def test_radius_clip(self):
        module = self.make_module(max_tangent_radius=2.0)
        point = module.expmap_origin(torch.full((2, 4), 1e6))
        self.assertTrue(torch.isfinite(point).all())
        bound = torch.cosh(torch.tensor(2.0)) / torch.sqrt(module.curvature)
        self.assertTrue(bool((point[..., 0] <= bound + 1e-5).all()))

    def test_gradients_reach_projection_and_curvature(self):
        module = self.make_module()
        hidden = torch.randn(2, 3, 12, requires_grad=True)
        euclidean, point = module(hidden)
        (euclidean.square().mean() + point[..., 1:].square().mean()).backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertIsNotNone(module.hyperbolic_projection.weight.grad)
        self.assertIsNotNone(module.raw_curvature.grad)
        self.assertTrue(torch.isfinite(module.raw_curvature.grad))

    def test_half_precision_input_geometry_is_float32(self):
        module = self.make_module()
        euclidean, point = module(torch.randn(2, 3, 12, dtype=torch.float16))
        self.assertEqual(euclidean.dtype, torch.float16)
        self.assertEqual(point.dtype, torch.float32)
        self.assertTrue(torch.isfinite(point).all())

    def test_half_precision_module_parameters_are_stable(self):
        module = self.make_module().half()
        hidden = torch.randn(2, 3, 12, dtype=torch.float32, requires_grad=True)
        euclidean, point = module(hidden)
        self.assertEqual(euclidean.dtype, torch.float32)
        self.assertEqual(point.dtype, torch.float32)
        (euclidean.square().mean() + point[..., 1:].square().mean()).backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertTrue(torch.isfinite(module.hyperbolic_projection.weight.grad).all())

    def test_float64_forward_preserves_double_geometry(self):
        module = self.make_module()
        hidden = torch.randn(2, 3, 12, dtype=torch.float64, requires_grad=True)
        euclidean, point = module(hidden)
        self.assertEqual(euclidean.dtype, torch.float64)
        self.assertEqual(point.dtype, torch.float64)
        norm = -point[..., 0].square() + point[..., 1:].square().sum(-1)
        expected = -1.0 / module.curvature.double()
        self.assertTrue(torch.allclose(norm, expected.expand_as(norm), atol=1e-10, rtol=1e-10))
        point.square().mean().backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())

    def test_score_and_invalid_arguments(self):
        score = dual_semantic_score(torch.randn(2, 5), torch.randn(2, 5), torch.tensor([.2, .4]), hyperbolic_weight=.5)
        self.assertEqual(tuple(score.shape), (2,))
        with self.assertRaises(ValueError):
            dual_semantic_score(torch.randn(2, 5), torch.randn(2, 5), torch.ones(2), hyperbolic_weight=-1)
        with self.assertRaises(ValueError):
            self.make_module(curvature_min=2.0, curvature_init=1.0)

if __name__ == "__main__": unittest.main()
