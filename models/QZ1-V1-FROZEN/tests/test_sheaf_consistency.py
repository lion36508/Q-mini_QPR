# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.sheaf_consistency import CellularSheafConsistency


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class CellularSheafTests(unittest.TestCase):
    def make_sheaf(self):
        return CellularSheafConsistency(
            3, 5, 4, ((0, 1), (1, 2), (2, 0))
        )

    def test_energy_psd_and_laplacian_is_energy_gradient(self):
        torch.manual_seed(910)
        module = self.make_sheaf()
        states = torch.randn(2, 3, 5, requires_grad=True)
        result = module(states)
        grad, = torch.autograd.grad(result.energy.sum(), states)
        self.assertTrue(bool((result.energy >= 0).all()))
        self.assertTrue(torch.allclose(grad, result.laplacian_action, atol=2e-5, rtol=2e-5))
        maps = module.restriction_maps()
        norms = torch.linalg.matrix_norm(maps, ord="fro", dim=(-2, -1))
        self.assertTrue(bool((norms <= 1.0 + 1e-6).all()))

    def test_diffusion_monotonically_decreases_fixed_sheaf_energy(self):
        torch.manual_seed(911)
        module = self.make_sheaf()
        states = torch.randn(4, 3, 5)
        result = module.diffuse(states, steps=4)
        self.assertEqual(tuple(result.states.shape), (4, 3, 5))
        differences = result.energy_history[1:] - result.energy_history[:-1]
        self.assertTrue(bool((differences <= 1e-6).all()))
        self.assertLessEqual(
            result.step_size,
            float(module(states).maximum_step_size) + 1e-7,
        )

    def test_rejects_unsafe_step_and_invalid_graph(self):
        module = self.make_sheaf()
        states = torch.randn(1, 3, 5)
        with self.assertRaises(ValueError):
            module.diffuse(states, step_size=100.0)
        with self.assertRaises(ValueError):
            CellularSheafConsistency(9, 4, 3, ((0, 1),))
        with self.assertRaises(ValueError):
            CellularSheafConsistency(3, 4, 3, ((0, 3),))


if __name__ == "__main__":
    unittest.main()
