# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1_v2.affine_scan import (
        compose_affine,
        hillis_steele_affine_scan,
        sequential_affine_scan,
    )


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class AffinePrefixScanTests(unittest.TestCase):
    def test_compose_affine_uses_chronological_noncommutative_order(self):
        left_a = torch.tensor([[1.0, 2.0], [0.0, 1.0]], dtype=torch.float64)
        left_b = torch.tensor([1.0, 2.0], dtype=torch.float64)
        right_a = torch.tensor([[2.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
        right_b = torch.tensor([3.0, -1.0], dtype=torch.float64)
        matrix, bias = compose_affine(left_a, left_b, right_a, right_b)
        initial = torch.tensor([0.5, -2.0], dtype=torch.float64)
        sequential = right_a @ (left_a @ initial + left_b) + right_b
        composed = matrix @ initial + bias
        torch.testing.assert_close(composed, sequential, atol=1e-12, rtol=1e-12)
        wrong_order = left_a @ (right_a @ initial + right_b) + left_b
        self.assertFalse(torch.allclose(composed, wrong_order))

    def test_hillis_steele_matches_sequential_every_prefix_for_many_lengths(self):
        for time in (0, 1, 2, 3, 5, 8, 17):
            torch.manual_seed(710 + time)
            batch, dimension = 3, 4
            matrices = torch.randn(batch, time, dimension, dimension, dtype=torch.float64) * 0.08
            identity = torch.eye(dimension, dtype=torch.float64).view(1, 1, dimension, dimension)
            matrices = matrices + identity
            biases = torch.randn(batch, time, dimension, dtype=torch.float64)
            initial = torch.randn(batch, dimension, dtype=torch.float64)
            expected_states, expected_final = sequential_affine_scan(matrices, biases, initial)
            actual_states, actual_final = hillis_steele_affine_scan(matrices, biases, initial)
            torch.testing.assert_close(actual_states, expected_states, atol=2e-11, rtol=2e-11)
            torch.testing.assert_close(actual_final, expected_final, atol=2e-11, rtol=2e-11)

    def test_chunk_continuation_matches_full_prefix_scan(self):
        torch.manual_seed(711)
        batch, time, dimension = 2, 13, 5
        matrices = torch.randn(batch, time, dimension, dimension, dtype=torch.float64) * 0.04
        matrices += torch.eye(dimension, dtype=torch.float64).view(1, 1, dimension, dimension)
        biases = torch.randn(batch, time, dimension, dtype=torch.float64)
        initial = torch.randn(batch, dimension, dtype=torch.float64)
        full_states, full_final = hillis_steele_affine_scan(matrices, biases, initial)
        first_states, first_final = hillis_steele_affine_scan(
            matrices[:, :5], biases[:, :5], initial
        )
        second_states, second_final = hillis_steele_affine_scan(
            matrices[:, 5:], biases[:, 5:], first_final
        )
        torch.testing.assert_close(
            torch.cat((first_states, second_states), dim=1),
            full_states, atol=2e-11, rtol=2e-11,
        )
        torch.testing.assert_close(second_final, full_final, atol=2e-11, rtol=2e-11)

    def test_delta_rule_affine_form_matches_direct_recurrence(self):
        torch.manual_seed(712)
        batch, time, value_dim, key_dim = 2, 7, 3, 4
        keys = torch.nn.functional.normalize(
            torch.randn(batch, time, key_dim, dtype=torch.float64), dim=-1
        )
        values = torch.randn(batch, time, value_dim, dtype=torch.float64)
        alpha = torch.rand(batch, time, dtype=torch.float64) * 0.9 + 0.05
        beta = torch.rand(batch, time, dtype=torch.float64) * 2.0
        eye = torch.eye(key_dim, dtype=torch.float64)
        outer = keys.unsqueeze(-1) * keys.unsqueeze(-2)
        right = alpha[..., None, None] * (
            eye.view(1, 1, key_dim, key_dim) - beta[..., None, None] * outer
        )
        # Transposed row-state form is the same because I-beta*k*k^T is symmetric.
        matrices = right.unsqueeze(1).expand(-1, value_dim, -1, -1, -1)
        biases = (
            beta[:, None, :, None]
            * values.transpose(1, 2).unsqueeze(-1)
            * keys[:, None, :, :]
        )
        initial = torch.randn(batch, value_dim, key_dim, dtype=torch.float64)
        states, final = hillis_steele_affine_scan(matrices, biases, initial)

        reference = initial
        reference_states = []
        for step in range(time):
            projected = torch.einsum("bvd,bd->bv", reference, keys[:, step])
            reference = (
                alpha[:, step, None, None]
                * (
                    reference
                    - beta[:, step, None, None]
                    * projected.unsqueeze(-1)
                    * keys[:, step, None, :]
                )
                + beta[:, step, None, None]
                * values[:, step, :, None]
                * keys[:, step, None, :]
            )
            reference_states.append(reference)
        expected = torch.stack(reference_states, dim=2)
        torch.testing.assert_close(states, expected, atol=3e-11, rtol=3e-11)
        torch.testing.assert_close(final, reference, atol=3e-11, rtol=3e-11)

    def test_forward_and_gradient_parity(self):
        torch.manual_seed(713)
        batch, time, dimension = 2, 6, 3
        base_a = torch.randn(batch, time, dimension, dimension, dtype=torch.float64) * 0.05
        base_a += torch.eye(dimension, dtype=torch.float64).view(1, 1, dimension, dimension)
        base_b = torch.randn(batch, time, dimension, dtype=torch.float64)
        base_x = torch.randn(batch, dimension, dtype=torch.float64)
        inputs_seq = [tensor.clone().requires_grad_() for tensor in (base_a, base_b, base_x)]
        inputs_par = [tensor.clone().requires_grad_() for tensor in (base_a, base_b, base_x)]
        states_seq, final_seq = sequential_affine_scan(*inputs_seq)
        states_par, final_par = hillis_steele_affine_scan(*inputs_par)
        loss_seq = states_seq.square().sum() + final_seq.square().sum()
        loss_par = states_par.square().sum() + final_par.square().sum()
        grads_seq = torch.autograd.grad(loss_seq, inputs_seq)
        grads_par = torch.autograd.grad(loss_par, inputs_par)
        torch.testing.assert_close(loss_par, loss_seq, atol=1e-10, rtol=1e-10)
        for left, right in zip(grads_seq, grads_par):
            torch.testing.assert_close(left, right, atol=2e-9, rtol=2e-9)

    def test_invalid_shapes_and_nonfinite_values_rejected(self):
        with self.assertRaises(ValueError):
            hillis_steele_affine_scan(
                torch.ones(2, 3, 4), torch.ones(2, 3, 4), torch.ones(2, 4)
            )
        matrices = torch.eye(2).view(1, 1, 2, 2).clone()
        biases = torch.ones(1, 1, 2)
        initial = torch.ones(1, 2)
        matrices[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "matrices contains NaN or Inf"):
            hillis_steele_affine_scan(matrices, biases, initial)


if __name__ == "__main__":
    unittest.main()
