# SPDX-License-Identifier: Apache-2.0
import math
import random
import unittest

from qz1.cayley_delta import cayley_delta_update, cayley_rotation
from qz1.delta_memory import delta_update, read_memory


def _frobenius_norm(matrix):
    return math.sqrt(math.fsum(value * value for row in matrix for value in row))


def _close_matrix(testcase, actual, expected, *, places=10):
    testcase.assertEqual(len(actual), len(expected))
    for actual_row, expected_row in zip(actual, expected):
        testcase.assertEqual(len(actual_row), len(expected_row))
        for actual_value, expected_value in zip(actual_row, expected_row):
            testcase.assertAlmostEqual(actual_value, expected_value, places=places)


def _transpose_product(matrix):
    return tuple(
        tuple(math.fsum(matrix[k][i] * matrix[k][j] for k in range(len(matrix))) for j in range(len(matrix)))
        for i in range(len(matrix))
    )


class CayleyRotationTests(unittest.TestCase):
    def test_identity_generator_returns_identity(self):
        self.assertEqual(cayley_rotation(((0.0, 0.0), (0.0, 0.0))), ((1.0, 0.0), (0.0, 1.0)))

    def test_two_dimensional_rotation_is_orthogonal_and_orientation_preserving(self):
        theta = 0.73
        tangent = math.tan(theta / 2.0)
        # With Q=(I-Ω/2)(I+Ω/2)^-1, this Ω sign produces +theta.
        omega = ((0.0, 2.0 * tangent), (-2.0 * tangent, 0.0))
        rotation = cayley_rotation(omega)
        cosine = math.cos(theta)
        sine = math.sin(theta)
        expected = ((cosine, -sine), (sine, cosine))
        _close_matrix(self, rotation, expected)
        _close_matrix(self, _transpose_product(rotation), ((1.0, 0.0), (0.0, 1.0)))
        determinant = rotation[0][0] * rotation[1][1] - rotation[0][1] * rotation[1][0]
        self.assertAlmostEqual(determinant, 1.0, places=10)

    def test_three_dimensional_block_rotation_leaves_third_axis_fixed(self):
        omega = ((0.0, -0.8, 0.0), (0.8, 0.0, 0.0), (0.0, 0.0, 0.0))
        rotation = cayley_rotation(omega)
        self.assertAlmostEqual(rotation[2][2], 1.0, places=12)
        self.assertAlmostEqual(rotation[0][2], 0.0, places=12)
        self.assertAlmostEqual(rotation[1][2], 0.0, places=12)

    def test_randomized_skew_generators_remain_orthogonal(self):
        rng = random.Random(2048)
        for dimension in (2, 3, 4, 5, 8):
            omega = [[0.0] * dimension for _ in range(dimension)]
            for i in range(dimension):
                for j in range(i + 1, dimension):
                    value = rng.uniform(-0.9, 0.9)
                    omega[i][j] = value
                    omega[j][i] = -value
            rotation = cayley_rotation(omega)
            identity = tuple(
                tuple(1.0 if i == j else 0.0 for j in range(dimension))
                for i in range(dimension)
            )
            _close_matrix(self, _transpose_product(rotation), identity, places=9)

    def test_rejects_non_skew_symmetric_and_non_square_inputs(self):
        with self.assertRaises(ValueError):
            cayley_rotation(((0.0, 1.0), (1.0, 0.0)))
        with self.assertRaises(ValueError):
            cayley_rotation(((0.0, 1.0, 2.0), (0.0, 1.0, 2.0)))
        with self.assertRaises(ValueError):
            cayley_rotation(((0.0,),), skew_tolerance=0.0)

    def test_roundoff_level_skew_error_is_projected_after_validation(self):
        omega = ((0.0, -0.5 + 1e-12), (0.5, 0.0))
        rotation = cayley_rotation(omega, skew_tolerance=1e-10)
        _close_matrix(self, _transpose_product(rotation), ((1.0, 0.0), (0.0, 1.0)))


class CayleyDeltaUpdateTests(unittest.TestCase):
    def test_zero_generator_matches_original_delta_rule(self):
        state = ((1.0, 2.0), (3.0, 4.0))
        key = (math.sqrt(0.5), math.sqrt(0.5))
        value = (5.0, 6.0)
        kwargs = {"alpha": 0.8, "beta": 1.2}
        expected = delta_update(state, key, value, **kwargs)
        actual = cayley_delta_update(
            state, key, value, ((0.0, 0.0), (0.0, 0.0)), **kwargs
        )
        _close_matrix(self, actual, expected, places=11)

    def test_beta_one_exact_overwrite_identity(self):
        root_third = 1.0 / math.sqrt(3.0)
        key = (root_third, root_third, root_third)
        state = ((1.0, 2.0, -1.0), (0.5, -3.0, 4.0))
        value = (2.25, -7.5)
        omega = ((0.0, -0.4, 0.2), (0.4, 0.0, -0.7), (-0.2, 0.7, 0.0))
        updated = cayley_delta_update(
            state, key, value, omega, alpha=0.91, beta=1.0
        )
        actual = read_memory(updated, key)
        for got, wanted in zip(actual, value):
            self.assertAlmostEqual(got, wanted, places=10)

    def test_beta_two_alpha_one_is_norm_preserving_without_write(self):
        state = ((1.0, 2.0, 3.0), (-2.0, 0.5, 4.0))
        key = (1.0, 0.0, 0.0)
        omega = ((0.0, -0.8, 0.3), (0.8, 0.0, -0.2), (-0.3, 0.2, 0.0))
        updated = cayley_delta_update(
            state, key, (0.0, 0.0), omega, alpha=1.0, beta=2.0
        )
        self.assertAlmostEqual(_frobenius_norm(updated), _frobenius_norm(state), places=10)

    def test_homogeneous_update_obeys_alpha_frobenius_bound(self):
        state = ((1.0, 2.0, 3.0), (-2.0, 0.5, 4.0))
        key = (0.0, 1.0, 0.0)
        omega = ((0.0, -0.8, 0.3), (0.8, 0.0, -0.2), (-0.3, 0.2, 0.0))
        alpha = 0.63
        updated = cayley_delta_update(
            state, key, (0.0, 0.0), omega, alpha=alpha, beta=1.7
        )
        self.assertLessEqual(
            _frobenius_norm(updated),
            alpha * _frobenius_norm(state) + 1e-10,
        )

    def test_rejects_bad_shapes_gates_and_non_unit_key(self):
        with self.assertRaises(ValueError):
            cayley_delta_update(((1.0, 0.0),), (1.0, 0.0), (1.0,), ((0.0,),), alpha=1.0, beta=1.0)
        with self.assertRaises(ValueError):
            cayley_delta_update(((1.0, 0.0),), (2.0, 0.0), (1.0,), ((0.0, 0.0), (0.0, 0.0)), alpha=1.0, beta=1.0)
        with self.assertRaises(ValueError):
            cayley_delta_update(((1.0, 0.0),), (1.0, 0.0), (1.0,), ((0.0, 0.0), (0.0, 0.0)), alpha=1.1, beta=1.0)
        with self.assertRaises(ValueError):
            cayley_delta_update(((1.0, 0.0),), (1.0, 0.0), (1.0,), ((0.0, 0.0), (0.0, 0.0)), alpha=1.0, beta=2.1)

    def test_inputs_are_not_mutated(self):
        state = [[1.0, 2.0], [3.0, 4.0]]
        original = [row[:] for row in state]
        cayley_delta_update(
            state, (1.0, 0.0), (2.0, 3.0), ((0.0, -0.2), (0.2, 0.0)),
            alpha=0.9, beta=1.0
        )
        self.assertEqual(state, original)


if __name__ == "__main__":
    unittest.main()
