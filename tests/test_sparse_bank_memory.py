# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.sparse_bank_memory import SparseBankDeltaMemory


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
