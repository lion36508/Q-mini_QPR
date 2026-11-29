# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.powerlaw_memory import PowerLawMultiPoleMemory


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class PowerLawMultiPoleMemoryTests(unittest.TestCase):
    def make_memory(self, **kwargs):
        return PowerLawMultiPoleMemory(
            model_dim=16, num_heads=2, key_dim=5, value_dim=4, **kwargs
        )

    def test_shapes_and_four_log_spaced_poles(self):
        torch.manual_seed(201)
        memory = self.make_memory(num_poles=4)
        hidden = torch.randn(2, 7, 16)
        output, state = memory(hidden, return_state=True)
        self.assertEqual(tuple(output.shape), (2, 7, 16))
        self.assertEqual(tuple(state.shape), (2, 4, 2, 4, 5))
        self.assertTrue(torch.all(memory.rates[1:] > memory.rates[:-1]))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(state).all())

    def test_each_pole_has_bounded_strict_contraction(self):
        memory = self.make_memory(num_poles=4)
        delta = torch.tensor([[memory.delta_min, memory.delta_max]])
        raw = torch.exp(-delta.unsqueeze(-1) * memory.rates.view(1, 1, -1))
        alpha = raw.clamp(max=1.0 - memory.contraction_floor)
        self.assertTrue(bool((alpha > 0.0).all()))
        self.assertTrue(bool((alpha < 1.0).all()))
        # At the slowest pole the float32 numeric floor is exercised.
        self.assertAlmostEqual(
            float(alpha[0, 0, 0]), 1.0 - memory.contraction_floor, places=7
        )


    def test_padding_mask_freezes_all_powerlaw_pole_states(self):
        torch.manual_seed(205)
        memory = self.make_memory(num_poles=3).eval()
        hidden = torch.randn(2, 6, 16)
        mask = torch.tensor([[True, True, True, False, False, False],
                             [True, True, True, True, True, True]])
        output, state = memory(hidden, valid_mask=mask, return_state=True)
        for row, length in ((0, 3), (1, 6)):
            alone_output, alone_state = memory(hidden[row:row + 1, :length], return_state=True)
            torch.testing.assert_close(output[row:row + 1, :length], alone_output,
                                       atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(state[row:row + 1], alone_state,
                                       atol=2e-6, rtol=2e-6)

    def test_beta_one_initialization_exactly_overwrites_current_key_per_pole(self):
        torch.manual_seed(204)
        memory = self.make_memory(num_poles=4).eval()
        hidden = torch.randn(2, 1, 16)
        _, state = memory(hidden, return_state=True)
        normalized = memory.input_norm(hidden)
        key = memory._safe_unit(
            memory.key_projection(normalized).reshape(2, 1, 2, 5).float()[:, 0],
            name="key",
        )
        value = torch.tanh(
            memory.value_projection(normalized).reshape(2, 1, 2, 4).float()[:, 0]
        )
        recovered = torch.einsum("bphvk,bhk->bphv", state, key)
        expected = value.unsqueeze(1).expand(-1, 4, -1, -1)
        self.assertTrue(torch.allclose(recovered, expected, atol=2e-6, rtol=2e-6))

    def test_log_quadrature_weights_are_finite_and_normalized(self):
        memory = self.make_memory(num_poles=4)
        gamma = torch.tensor([[0.05, 0.5, 0.95]])
        weights = memory.mixture_weights(gamma)
        self.assertEqual(tuple(weights.shape), (1, 3, 4))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue(torch.allclose(
            weights.sum(dim=-1), torch.ones(1, 3), atol=1e-7, rtol=1e-7
        ))
        self.assertTrue(bool((weights >= 0.0).all()))

    def test_zero_time_chunk_preserves_initial_state(self):
        memory = self.make_memory(num_poles=4)
        hidden = torch.empty(2, 0, 16)
        initial = torch.randn(2, 4, 2, 4, 5)
        output, state = memory(hidden, initial_state=initial, return_state=True)
        self.assertEqual(tuple(output.shape), (2, 0, 16))
        self.assertTrue(torch.equal(state, initial))

    def test_chunk_continuation_matches_full_sequence(self):
        torch.manual_seed(202)
        memory = self.make_memory(num_poles=4).eval()
        hidden = torch.randn(2, 11, 16)
        full, full_state = memory(hidden, return_state=True)
        first, first_state = memory(hidden[:, :4], return_state=True)
        second, second_state = memory(
            hidden[:, 4:], initial_state=first_state, return_state=True
        )
        joined = torch.cat((first, second), dim=1)
        self.assertTrue(torch.allclose(joined, full, atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.allclose(second_state, full_state, atol=2e-6, rtol=2e-6))

    def test_gradients_reach_input_poles_and_learned_time_controls(self):
        torch.manual_seed(203)
        memory = self.make_memory(num_poles=4).double()
        hidden = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
        output, state = memory(hidden, return_state=True)
        (output.square().mean() + state.square().mean()).backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all())
        for parameter in (
            memory.query_projection.weight,
            memory.key_projection.weight,
            memory.value_projection.weight,
            memory.delta_projection.weight,
            memory.gamma_projection.weight,
            memory.beta_projection.weight,
            memory.output_projection.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_rejects_wrong_state_shape_and_invalid_configuration(self):
        memory = self.make_memory(num_poles=4)
        with self.assertRaises(ValueError):
            memory(torch.randn(1, 3, 16), initial_state=torch.zeros(1, 2, 2, 4, 5))
        with self.assertRaises(ValueError):
            self.make_memory(lambda_min=0.0)
        with self.assertRaises(ValueError):
            self.make_memory(gamma_min=0.5, gamma_max=0.5)
        with self.assertRaises(ValueError):
            self.make_memory(delta_min=2.0, delta_max=1.0)

    def test_debug_mode_rejects_nonfinite_hidden(self):
        memory = self.make_memory(num_poles=4, debug_checks=True)
        hidden = torch.randn(1, 2, 16)
        hidden[0, 1, 0] = float("nan")
        with self.assertRaises((ValueError, FloatingPointError)):
            memory(hidden)


if __name__ == "__main__":
    unittest.main()
