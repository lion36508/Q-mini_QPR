# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1_v2.memory.sparse_bank import SparseBankDeltaMemory


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class SparseBankDeltaMemoryTests(unittest.TestCase):
    def make_memory(self, **kwargs):
        options = {
            "model_dim": 16,
            "num_banks": 8,
            "active_banks": 2,
            "num_heads": 2,
            "key_dim": 5,
            "value_dim": 4,
        }
        options.update(kwargs)
        return SparseBankDeltaMemory(**options)

    def test_shapes_and_fixed_state_size(self):
        torch.manual_seed(601)
        memory = self.make_memory()
        short = torch.randn(2, 3, 16)
        long = torch.randn(2, 257, 16)
        short_out, short_state = memory(short, return_state=True)
        long_out, long_state = memory(long, return_state=True)
        expected = (2, 8, 2, 4, 5)
        self.assertEqual(tuple(short_out.shape), (2, 3, 16))
        self.assertEqual(tuple(long_out.shape), (2, 257, 16))
        self.assertEqual(tuple(short_state.shape), expected)
        self.assertEqual(tuple(long_state.shape), expected)
        self.assertTrue(torch.isfinite(long_out).all())
        self.assertTrue(torch.isfinite(long_state).all())

    def test_inactive_banks_are_bitwise_frozen(self):
        torch.manual_seed(602)
        memory = self.make_memory().eval()
        hidden = torch.randn(3, 1, 16)
        initial = torch.randn(3, 8, 2, 4, 5)
        _, bank_ids = memory._route(hidden[:, 0])
        _, final = memory(hidden, initial_state=initial, return_state=True)
        active_mask = torch.zeros(3, 8, dtype=torch.bool)
        active_mask.scatter_(1, bank_ids, True)
        self.assertTrue(torch.equal(final[~active_mask], initial[~active_mask]))
        self.assertTrue(bool((final[active_mask] != initial[active_mask]).any()))

    def test_router_ties_choose_lowest_bank_indices_deterministically(self):
        memory = self.make_memory(num_banks=8, active_banks=3)
        with torch.no_grad():
            memory.router.weight.zero_()
            memory.router.bias.zero_()
        hidden = torch.randn(4, 16)
        weights_a, ids_a = memory._route(hidden)
        weights_b, ids_b = memory._route(hidden)
        self.assertTrue(torch.equal(ids_a, torch.tensor([[0, 1, 2]] * 4)))
        self.assertTrue(torch.equal(ids_a, ids_b))
        self.assertTrue(torch.equal(weights_a, weights_b))
        self.assertTrue(torch.allclose(
            weights_a, torch.full((4, 3), 1.0 / 3.0), atol=1e-7, rtol=1e-7
        ))

    def test_rejects_nonfinite_inputs_and_initial_state_without_debug_mode(self):
        memory = self.make_memory()
        hidden = torch.randn(1, 3, 16)
        bad_hidden = hidden.clone()
        bad_hidden[0, 1, 2] = float("nan")
        with self.assertRaisesRegex(ValueError, "hidden contains NaN or Inf"):
            memory(bad_hidden)
        bad_state = torch.zeros(1, 8, 2, 4, 5)
        bad_state[0, 0, 0, 0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "initial_state contains NaN or Inf"):
            memory(hidden, initial_state=bad_state)

    def test_padding_mask_freezes_bank_state_and_matches_unpadded_streams(self):
        torch.manual_seed(606)
        memory = self.make_memory().eval()
        hidden = torch.randn(2, 7, 16)
        mask = torch.tensor([
            [True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True],
        ])
        padded_output, padded_state = memory(hidden, valid_mask=mask, return_state=True)
        for row, length in ((0, 3), (1, 7)):
            single_output, single_state = memory(
                hidden[row:row + 1, :length], return_state=True
            )
            torch.testing.assert_close(
                padded_output[row:row + 1, :length], single_output,
                atol=2e-6, rtol=2e-6,
            )
            torch.testing.assert_close(
                padded_state[row:row + 1], single_state,
                atol=2e-6, rtol=2e-6,
            )

    def test_router_and_recurrent_memory_are_causal_and_batch_independent(self):
        torch.manual_seed(607)
        memory = self.make_memory().eval()
        first = torch.randn(1, 9, 16)
        changed_future = first.clone()
        changed_future[:, 6:] += 5.0
        output_a = memory(first)
        output_b = memory(changed_future)
        torch.testing.assert_close(output_a[:, :6], output_b[:, :6],
                                   atol=2e-6, rtol=2e-6)

        other = torch.randn(1, 9, 16)
        alone = memory(first)
        together = memory(torch.cat((first, other), dim=0))
        torch.testing.assert_close(alone[0], together[0],
                                   atol=2e-6, rtol=2e-6)
        permuted = memory(torch.cat((other, first), dim=0))
        torch.testing.assert_close(together[0], permuted[1],
                                   atol=2e-6, rtol=2e-6)

    def test_beta_one_exactly_overwrites_selected_bank_key(self):
        torch.manual_seed(603)
        memory = self.make_memory().eval()
        hidden = torch.randn(2, 1, 16)
        _, state = memory(hidden, return_state=True)
        key = memory._safe_unit(
            memory._stable_linear(memory.key_projection, hidden[:, 0]).reshape(2, 2, 5),
            name="test_key",
        )
        expected = torch.tanh(
            memory._stable_linear(memory.value_projection, hidden[:, 0]).reshape(2, 2, 4)
        )
        _, bank_ids = memory._route(hidden[:, 0])
        gather_index = bank_ids[:, :, None, None, None].expand(2, 2, 2, 4, 5)
        selected_state = state.gather(1, gather_index)
        recovered = torch.einsum("bmhvk,bhk->bmhv", selected_state, key)
        target = expected.unsqueeze(1).expand(-1, 2, -1, -1)
        self.assertTrue(torch.allclose(recovered, target, atol=3e-6, rtol=3e-6))

    def test_chunk_continuation_matches_full_sequence(self):
        torch.manual_seed(604)
        memory = self.make_memory().eval()
        hidden = torch.randn(2, 13, 16)
        full, full_state = memory(hidden, return_state=True)
        first, first_state = memory(hidden[:, :5], return_state=True)
        second, second_state = memory(
            hidden[:, 5:], initial_state=first_state, return_state=True
        )
        self.assertTrue(torch.allclose(
            torch.cat((first, second), dim=1), full, atol=2e-6, rtol=2e-6
        ))
        self.assertTrue(torch.allclose(second_state, full_state, atol=2e-6, rtol=2e-6))

    def test_gradients_reach_router_projections_and_inputs(self):
        torch.manual_seed(605)
        memory = self.make_memory()
        hidden = torch.randn(2, 6, 16, requires_grad=True)
        output, state = memory(hidden, return_state=True)
        (output.square().mean() + state.square().mean()).backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all())
        for parameter in (
            memory.router.weight,
            memory.query_projection.weight,
            memory.key_projection.weight,
            memory.value_projection.weight,
            memory.gate_projection.weight,
            memory.output_projection.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_empty_sequence_preserves_supplied_state(self):
        memory = self.make_memory()
        hidden = torch.empty(2, 0, 16)
        initial = torch.randn(2, 8, 2, 4, 5)
        output, final = memory(hidden, initial_state=initial, return_state=True)
        self.assertEqual(tuple(output.shape), (2, 0, 16))
        self.assertTrue(torch.equal(final, initial))

    def test_half_precision_input_uses_fp32_state(self):
        memory = self.make_memory()
        hidden = torch.randn(2, 4, 16, dtype=torch.float16)
        output, state = memory(hidden, return_state=True)
        self.assertEqual(output.dtype, torch.float16)
        self.assertEqual(state.dtype, torch.float32)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(state).all())

    def test_rejects_invalid_dimensions_state_and_nonfinite_debug_input(self):
        with self.assertRaises(ValueError):
            self.make_memory(active_banks=9)
        with self.assertRaises(ValueError):
            self.make_memory(alpha_init=1.0)
        with self.assertRaises(ValueError):
            self.make_memory(beta_init=2.0)
        memory = self.make_memory()
        with self.assertRaises(ValueError):
            memory(torch.randn(1, 2, 16), initial_state=torch.zeros(1, 8, 2, 4, 6))
        debug_memory = self.make_memory(debug_checks=True)
        invalid = torch.randn(1, 2, 16)
        invalid[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            debug_memory(invalid)


if __name__ == "__main__":
    unittest.main()
