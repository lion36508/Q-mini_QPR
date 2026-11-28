import math
import unittest

from qz1.delta_memory import delta_update, read_memory, zero_state


class DeltaMemoryTests(unittest.TestCase):
    def test_zero_state_shape(self):
        state = zero_state(3, 2)
        self.assertEqual(len(state), 3)
        self.assertTrue(all(len(row) == 2 for row in state))
        self.assertEqual(state, ((0.0, 0.0),) * 3)

    def test_unit_key_write_identity(self):
        state = zero_state(2, 2)
        key = (1.0, 0.0)
        value = (2.5, -3.0)
        updated = delta_update(state, key, value, alpha=1.0, beta=1.0)
        self.assertEqual(read_memory(updated, key), value)

    def test_orthogonal_key_is_preserved_without_decay(self):
        state = ((2.0, 0.0), (-1.0, 0.0))
        key = (0.0, 1.0)
        query = (1.0, 0.0)
        updated = delta_update(state, key, (7.0, 8.0), alpha=1.0, beta=1.0)
        self.assertEqual(read_memory(updated, query), (2.0, -1.0))

    def test_decay_applies_to_orthogonal_read(self):
        state = ((2.0, 0.0), (0.0, 4.0))
        updated = delta_update(
            state, (0.0, 1.0), (1.0, 1.0), alpha=0.5, beta=1.0
        )
        self.assertEqual(read_memory(updated, (1.0, 0.0)), (1.0, 0.0))

    def test_input_state_is_not_mutated(self):
        state = ((1.0, 0.0), (0.0, 1.0))
        before = tuple(tuple(row) for row in state)
        delta_update(state, (1.0, 0.0), (3.0, 4.0), alpha=1.0, beta=1.0)
        self.assertEqual(state, before)

    def test_rejects_shape_gate_and_non_finite_errors(self):
        with self.assertRaises(ValueError):
            delta_update(((1.0, 0.0),), (1.0,), (1.0,), alpha=1.0, beta=1.0)
        with self.assertRaises(ValueError):
            delta_update(((1.0, 0.0),), (1.0, 0.0), (1.0,), alpha=1.1, beta=1.0)
        with self.assertRaises(ValueError):
            delta_update(((1.0, 0.0),), (1.0, 0.0), (1.0,), alpha=1.0, beta=2.1)
        with self.assertRaises(ValueError):
            delta_update(((math.nan, 0.0),), (1.0, 0.0), (1.0,), alpha=1.0, beta=1.0)

    def test_general_matrix_update_matches_explicit_reference(self):
        root_half = math.sqrt(0.5)
        state = ((1.0, 2.0), (3.0, 4.0))
        key = (root_half, root_half)
        value = (5.0, 6.0)
        alpha = 0.8
        beta = 1.2

        projected = tuple(
            sum(state[row][col] * key[col] for col in range(2))
            for row in range(2)
        )
        expected = tuple(
            tuple(
                alpha * state[row][col]
                - alpha * beta * projected[row] * key[col]
                + beta * value[row] * key[col]
                for col in range(2)
            )
            for row in range(2)
        )
        actual = delta_update(state, key, value, alpha=alpha, beta=beta)
        for actual_row, expected_row in zip(actual, expected):
            for actual_value, expected_value in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual_value, expected_value, places=12)

    def test_requires_normalized_keys_and_queries(self):
        with self.assertRaises(ValueError):
            delta_update(((0.0, 0.0),), (2.0, 0.0), (1.0,), alpha=1.0, beta=1.0)
        with self.assertRaises(ValueError):
            read_memory(((0.0, 0.0),), (0.5, 0.0))


if __name__ == "__main__":
    unittest.main()
