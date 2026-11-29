# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.means_ends_planner import (
        BidirectionalMeansEndsPlanner,
        finite_neumann_successor,
    )


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class MeansEndsPlannerTests(unittest.TestCase):
    def test_forward_backward_bridge_shapes_and_gradients(self):
        torch.manual_seed(930)
        planner = BidirectionalMeansEndsPlanner(12, latent_steps=4)
        current = torch.randn(3, 12, requires_grad=True)
        result = planner(current)
        self.assertEqual(tuple(result.forward_state.shape), (3, 12))
        self.assertEqual(tuple(result.backward_state.shape), (3, 12))
        self.assertEqual(tuple(result.plan_state.shape), (3, 12))
        self.assertTrue(bool((result.bridge_energy >= 0).all()))
        result.plan_state.square().mean().backward()
        self.assertTrue(torch.isfinite(current.grad).all())
        self.assertTrue(torch.isfinite(planner.goal_projection.weight.grad).all())
        self.assertTrue(torch.isfinite(planner.bridge_projection.weight.grad).all())

    def test_finite_neumann_matches_truncated_series_and_bound(self):
        transition = torch.tensor([[0.7, 0.3, 0.0], [0.2, 0.5, 0.3], [0.0, 0.4, 0.6]])
        rewards = torch.tensor([1.0, 0.0, -1.0])
        result = finite_neumann_successor(transition, rewards, discount=0.8, steps=4)
        identity = torch.eye(3)
        exact = torch.linalg.inv(identity - 0.8 * transition)
        error = torch.linalg.matrix_norm(result.matrix - exact, ord=float("inf"))
        self.assertLessEqual(float(error), result.truncation_bound + 1e-6)
        self.assertTrue(torch.allclose(result.value, result.matrix @ rewards))
        self.assertTrue(torch.allclose(result.matrix, result.matrix.T, atol=1.0) is False)

    def test_successor_accepts_batched_rewards_and_zero_steps(self):
        transition = torch.tensor([[0.5, 0.5], [0.2, 0.8]])
        rewards = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        result = finite_neumann_successor(transition, rewards, discount=0.5, steps=0)
        self.assertEqual(tuple(result.value.shape), (2, 2))
        self.assertTrue(torch.equal(result.matrix, torch.eye(2)))

    def test_invalid_transition_and_parameters_fail_closed(self):
        with self.assertRaises(ValueError):
            finite_neumann_successor(torch.tensor([[1.0, 1.0], [0.0, 1.0]]), torch.ones(2))
        with self.assertRaises(ValueError):
            finite_neumann_successor(torch.tensor([[1.0]]), torch.ones(1), discount=1.0)
        with self.assertRaises(ValueError):
            finite_neumann_successor(torch.eye(17) / 1.0, torch.ones(17))


if __name__ == "__main__":
    unittest.main()
