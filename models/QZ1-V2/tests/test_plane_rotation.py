# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import torch

from qz1_v2.memory.plane_rotation import (
    apply_rank2_plane_rotation,
    orthonormalize_plane,
)


class Rank2PlaneRotationTests(unittest.TestCase):
    def test_orthonormalization_and_deterministic_degenerate_fallback(self):
        u = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
        v = torch.tensor([[2.0, 4.0, 6.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
        uh, vh = orthonormalize_plane(u, v)
        torch.testing.assert_close(torch.linalg.vector_norm(uh, dim=-1), torch.ones(2, dtype=torch.float64))
        torch.testing.assert_close(torch.linalg.vector_norm(vh, dim=-1), torch.ones(2, dtype=torch.float64))
        torch.testing.assert_close((uh * vh).sum(-1), torch.zeros(2, dtype=torch.float64))
        uh2, vh2 = orthonormalize_plane(u, v)
        self.assertTrue(torch.equal(uh, uh2))
        self.assertTrue(torch.equal(vh, vh2))

    def test_theta_zero_is_identity(self):
        torch.manual_seed(2101)
        state = torch.randn(2, 3, 7, dtype=torch.float64)
        u = torch.randn(7, dtype=torch.float64)
        v = torch.randn(7, dtype=torch.float64)
        result = apply_rank2_plane_rotation(state, u, v, 0.0)
        torch.testing.assert_close(result, state, atol=1e-12, rtol=1e-12)

    def test_inverse_angle_reverses_rotation(self):
        torch.manual_seed(2102)
        state = torch.randn(2, 4, 9, dtype=torch.float64)
        u = torch.randn(9, dtype=torch.float64)
        v = torch.randn(9, dtype=torch.float64)
        rotated = apply_rank2_plane_rotation(state, u, v, 0.37)
        restored = apply_rank2_plane_rotation(rotated, u, v, -0.37)
        torch.testing.assert_close(restored, state, atol=2e-12, rtol=2e-12)

    def test_rotation_preserves_frobenius_norm(self):
        torch.manual_seed(2103)
        state = torch.randn(3, 5, 17, dtype=torch.float64)
        u = torch.randn(17, dtype=torch.float64)
        v = torch.randn(17, dtype=torch.float64)
        rotated = apply_rank2_plane_rotation(state, u, v, 0.8)
        before = torch.linalg.vector_norm(state, dim=(-2, -1))
        after = torch.linalg.vector_norm(rotated, dim=(-2, -1))
        torch.testing.assert_close(after, before, atol=2e-12, rtol=2e-12)

    def test_matches_independent_dense_plane_rotation(self):
        torch.manual_seed(2104)
        batch, value_dim, key_dim = 2, 3, 7
        state = torch.randn(batch, value_dim, key_dim, dtype=torch.float64)
        u = torch.randn(key_dim, dtype=torch.float64)
        v = torch.randn(key_dim, dtype=torch.float64)
        uh, vh = orthonormalize_plane(u, v)
        theta = 0.29
        identity = torch.eye(key_dim, dtype=torch.float64)
        dense = (
            identity
            + (math.cos(theta) - 1.0) * (
                torch.outer(uh, uh) + torch.outer(vh, vh)
            )
            + math.sin(theta) * (
                torch.outer(uh, vh) - torch.outer(vh, uh)
            )
        )
        expected = torch.matmul(state, dense)
        actual = apply_rank2_plane_rotation(state, u, v, theta)
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)

    def test_batched_theta_and_planes(self):
        torch.manual_seed(2105)
        state = torch.randn(2, 4, 6, dtype=torch.float64)
        u = torch.randn(2, 6, dtype=torch.float64)
        v = torch.randn(2, 6, dtype=torch.float64)
        theta = torch.tensor([0.1, -0.3], dtype=torch.float64)
        result = apply_rank2_plane_rotation(state, u, v, theta)
        self.assertEqual(tuple(result.shape), tuple(state.shape))
        self.assertTrue(torch.isfinite(result).all())

    def test_gradcheck(self):
        torch.manual_seed(2106)
        state = torch.randn(1, 2, 4, dtype=torch.float64, requires_grad=True)
        u = torch.tensor([1.0, 0.2, -0.4, 0.7], dtype=torch.float64, requires_grad=True)
        v = torch.tensor([0.1, 1.0, 0.3, -0.2], dtype=torch.float64, requires_grad=True)
        theta = torch.tensor(0.23, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda s, a, b, t: apply_rank2_plane_rotation(s, a, b, t),
            (state, u, v, theta), eps=1e-6, atol=2e-5, rtol=2e-4,
        ))

    def test_invalid_and_nonfinite_inputs_fail_clearly(self):
        state = torch.ones(2, 3, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "finite"):
            apply_rank2_plane_rotation(state, torch.tensor([1.0, float("nan"), 0.0]),
                                       torch.tensor([0.0, 1.0, 0.0]), 0.1)
        with self.assertRaises(ValueError):
            apply_rank2_plane_rotation(torch.ones(1, 1), torch.ones(1), torch.ones(1), 0.1)
        with self.assertRaises(ValueError):
            apply_rank2_plane_rotation(state, torch.ones(3), torch.ones(3), float("nan"))


if __name__ == "__main__":
    unittest.main()
