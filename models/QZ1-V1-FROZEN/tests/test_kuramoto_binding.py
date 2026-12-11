# SPDX-License-Identifier: Apache-2.0
import unittest
import math

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.kuramoto_binding import KuramotoPhaseBinding


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class KuramotoBindingTests(unittest.TestCase):
    def test_phase_shapes_ranges_and_synchrony(self):
        torch.manual_seed(920)
        module = KuramotoPhaseBinding(12)
        vectors = torch.randn(2, 5, 12)
        phases = torch.rand(2, 5) * (2 * math.pi)
        result = module(vectors, phases)
        self.assertEqual(tuple(result.phases.shape), (2, 5))
        self.assertEqual(tuple(result.coupling_matrix.shape), (2, 5, 5))
        self.assertTrue(bool(((result.phases >= 0) & (result.phases < 2 * math.pi)).all()))
        self.assertTrue(bool(((result.synchrony >= 0) & (result.synchrony <= 1)).all()))
        self.assertTrue(torch.allclose(result.coupling_matrix, result.coupling_matrix.transpose(1, 2), atol=1e-6))
        self.assertTrue(torch.allclose(result.phase_weights.sum(-1), torch.ones(2, 5), atol=1e-6))

    def test_phase_gate_zeroes_quadrature_separated_items(self):
        module = KuramotoPhaseBinding(4, max_items=3, step_size=0.01)
        with torch.no_grad():
            module.omega_weights.zero_()
            module.binding_weights.zero_()
        vectors = torch.randn(1, 3, 4)
        phases = torch.tensor([[0.0, math.pi / 2, math.pi]])
        result = module(vectors, phases)
        self.assertTrue(torch.equal(result.phase_weights[0, 0, 1], torch.tensor(0.0)))
        self.assertTrue(torch.equal(result.phase_weights[0, 0, 2], torch.tensor(0.0)))
        self.assertGreater(float(result.phase_weights[0, 0, 0]), 0.99)

    def test_circular_wraparound_is_respected(self):
        module = KuramotoPhaseBinding(3, max_items=2, step_size=0.01)
        with torch.no_grad():
            module.omega_weights.zero_()
            module.binding_weights.zero_()
        vectors = torch.randn(1, 2, 3)
        phases = torch.tensor([[0.0, 2 * math.pi - math.pi / 3]])
        result = module(vectors, phases)
        self.assertGreater(float(result.phase_weights[0, 0, 1]), 0.0)

    def test_gradients_reach_binding_parameters(self):
        module = KuramotoPhaseBinding(6)
        vectors = torch.randn(2, 4, 6, requires_grad=True)
        phases = torch.randn(2, 4, requires_grad=True)
        result = module(vectors, phases)
        result.bound_vectors.square().mean().backward()
        self.assertTrue(torch.isfinite(vectors.grad).all())
        self.assertTrue(torch.isfinite(phases.grad).all())
        self.assertTrue(torch.isfinite(module.binding_weights.grad).all())

    def test_rejects_more_than_eight_items(self):
        module = KuramotoPhaseBinding(4)
        with self.assertRaises(ValueError):
            module(torch.randn(1, 9, 4), torch.zeros(1, 9))


if __name__ == "__main__":
    unittest.main()
