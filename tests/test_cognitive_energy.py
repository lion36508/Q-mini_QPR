# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.cognitive_energy import (
        BirkhoffResidualMixer,
        UnifiedCognitiveEnergy,
        UnifiedExecutivePolicy,
        delta_contraction_report,
        port_hamiltonian_energy_rate,
    )


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class CognitiveEnergyTests(unittest.TestCase):
    def test_unified_energy_is_nonnegative_and_uses_positive_lyapunov_part(self):
        energy = UnifiedCognitiveEnergy()
        result = energy(
            torch.tensor([0.2, 0.3]),
            torch.tensor([0.1, 0.2]),
            torch.tensor([0.0, 0.4]),
            torch.tensor([0.3, 0.1]),
            torch.tensor([0.2, 0.1]),
            torch.tensor([-0.5, 0.8]),
        )
        self.assertTrue(bool((result.total >= 0).all()))
        self.assertAlmostEqual(float(result.positive_lyapunov[0]), 0.0)
        self.assertAlmostEqual(float(result.positive_lyapunov[1]), 0.8)

    def test_executive_policy_has_three_actions_and_normalized_probabilities(self):
        policy = UnifiedExecutivePolicy(12)
        out = policy(
            torch.randn(3, 12), torch.rand(3), torch.rand(3),
            torch.randn(3), torch.rand(3),
        )
        self.assertEqual(tuple(out.logits.shape), (3, 3))
        self.assertTrue(torch.allclose(out.probabilities.sum(-1), torch.ones(3)))
        self.assertTrue(bool(((out.actions >= 0) & (out.actions <= 2)).all()))

    def test_birkhoff_mixer_is_doubly_stochastic_and_spectral_norm_one(self):
        torch.manual_seed(830)
        mixer = BirkhoffResidualMixer(5)
        matrix = mixer.matrix()
        self.assertTrue(bool((matrix >= 0).all()))
        self.assertTrue(torch.allclose(matrix.sum(dim=0), torch.ones(5, dtype=torch.float64), atol=1e-12))
        self.assertTrue(torch.allclose(matrix.sum(dim=1), torch.ones(5, dtype=torch.float64), atol=1e-12))
        self.assertAlmostEqual(float(torch.linalg.matrix_norm(matrix, ord=2)), 1.0, places=10)
        streams = torch.randn(2, 5, 7, requires_grad=True)
        mixer(streams).square().mean().backward()
        self.assertTrue(torch.isfinite(streams.grad).all())
        self.assertTrue(torch.isfinite(mixer.logits.grad).all())

    def test_delta_contraction_requires_unit_delta_parameter_range(self):
        report = delta_contraction_report(torch.tensor([0.99, 0.8]), torch.tensor([1.0, 1.8]))
        self.assertTrue(report.strictly_contractive)
        self.assertLess(float(report.maximum_bound), 1.0)
        with self.assertRaises(ValueError):
            delta_contraction_report(torch.tensor([1.0]), torch.tensor([1.0]))
        with self.assertRaises(ValueError):
            delta_contraction_report(torch.tensor([0.9]), torch.tensor([2.1]))

    def test_port_hamiltonian_dissipation_inequality(self):
        grad = torch.tensor([[1.0, -2.0], [0.5, 0.5]])
        r = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
        b = torch.tensor([[1.0], [0.5]])
        e = torch.tensor([[0.25], [-0.5]])
        result = port_hamiltonian_energy_rate(grad, r, b, e)
        self.assertTrue(bool((result.dissipation_rate >= 0).all()))
        self.assertTrue(bool((result.energy_rate <= result.supply_rate + 1e-6).all()))
        with self.assertRaises(ValueError):
            port_hamiltonian_energy_rate(grad, torch.tensor([[1.0, 2.0], [0.0, 1.0]]), b, e)
        with self.assertRaises(ValueError):
            port_hamiltonian_energy_rate(grad, torch.tensor([[1.0, 0.0], [0.0, -1.0]]), b, e)


if __name__ == "__main__":
    unittest.main()
