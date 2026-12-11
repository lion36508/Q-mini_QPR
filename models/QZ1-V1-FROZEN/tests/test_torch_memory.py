# SPDX-License-Identifier: Apache-2.0
import unittest
import math

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    import torch.nn.functional as F
    from qz1.torch_memory import BlockCayleyDeltaMemory
    from qz1.model_block import QMiniLDLBlock
else:
    F = None
    BlockCayleyDeltaMemory = None
    QMiniLDLBlock = None


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class BlockCayleyDeltaMemoryTests(unittest.TestCase):

    def test_optional_power_law_branch_preserves_attention_free_block_contract(self):
        torch.manual_seed(201)
        block = QMiniLDLBlock(
            model_dim=16, num_heads=2, key_dim=5, value_dim=4,
            power_law_poles=4,
        )
        hidden = torch.randn(2, 6, 16, requires_grad=True)
        output, cayley_state, power_state = block(
            hidden, return_state=True
        )
        self.assertEqual(tuple(output.shape), (2, 6, 16))
        self.assertEqual(tuple(cayley_state.shape), (2, 2, 4, 5))
        self.assertEqual(tuple(power_state.shape), (2, 4, 2, 4, 5))
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertTrue(torch.isfinite(block.power_law_memory.delta_projection.weight.grad).all())

    def test_shapes_multihead_and_odd_key_dimension(self):
        torch.manual_seed(11)
        layer = BlockCayleyDeltaMemory(num_heads=3, key_dim=5, value_dim=4)
        query = torch.randn(2, 7, 3, 5)
        key = torch.randn_like(query)
        value = torch.randn(2, 7, 3, 4)
        output, state = layer(query, key, value, return_state=True)
        self.assertEqual(tuple(output.shape), (2, 7, 3, 4))
        self.assertEqual(tuple(state.shape), (2, 3, 4, 5))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(state).all())


    def test_padding_mask_freezes_fast_memory_state(self):
        torch.manual_seed(25)
        layer = BlockCayleyDeltaMemory(1, 4, 3).eval()
        query = torch.randn(2, 5, 1, 4)
        key = torch.randn_like(query)
        value = torch.randn(2, 5, 1, 3)
        mask = torch.tensor([[True, True, True, False, False],
                             [True, True, True, True, True]])
        padded_output, padded_state = layer(
            query, key, value, valid_mask=mask, return_state=True
        )
        for row, length in ((0, 3), (1, 5)):
            alone_output, alone_state = layer(
                query[row:row + 1, :length],
                key[row:row + 1, :length],
                value[row:row + 1, :length],
                return_state=True,
            )
            torch.testing.assert_close(padded_output[row:row + 1, :length], alone_output,
                                       atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(padded_state[row:row + 1], alone_state,
                                       atol=1e-6, rtol=1e-6)

    def test_exact_write_overwrites_key_projection_to_value(self):
        torch.manual_seed(18)
        layer = BlockCayleyDeltaMemory(2, 6, 4).double()
        with torch.no_grad():
            layer.rotation_weight.normal_(std=0.4)
            layer.rotation_bias.normal_(std=0.3)
        key = torch.randn(3, 2, 6, dtype=torch.float64)
        value = torch.randn(3, 2, 4, dtype=torch.float64)
        query = torch.randn_like(key)
        initial = torch.randn(3, 2, 4, 6, dtype=torch.float64)
        read, state = layer.write_exact(
            key, value, query=query, initial_state=initial
        )
        normalized_key = F.normalize(key, dim=-1)
        retrieved = (state * normalized_key.unsqueeze(-2)).sum(dim=-1)
        self.assertTrue(torch.allclose(retrieved, value, atol=2e-7, rtol=2e-7))
        self.assertEqual(tuple(read.shape), (3, 2, 4))
        self.assertEqual(tuple(state.shape), (3, 2, 4, 6))

    def test_exact_write_has_finite_gradients(self):
        layer = BlockCayleyDeltaMemory(1, 4, 3).double()
        key = torch.randn(2, 1, 4, dtype=torch.float64, requires_grad=True)
        value = torch.randn(2, 1, 3, dtype=torch.float64, requires_grad=True)
        read, state = layer.write_exact(key, value)
        (read.square().mean() + state.square().mean()).backward()
        self.assertTrue(torch.isfinite(key.grad).all())
        self.assertTrue(torch.isfinite(value.grad).all())
        self.assertIsNotNone(layer.rotation_weight.grad)
        self.assertTrue(torch.isfinite(layer.rotation_weight.grad).all())

    def test_zero_rotation_matches_gated_delta_baseline(self):
        torch.manual_seed(12)
        layer = BlockCayleyDeltaMemory(2, 4, 3).double()
        query = torch.randn(2, 6, 2, 4, dtype=torch.float64)
        key = torch.randn_like(query)
        value = torch.randn(2, 6, 2, 3, dtype=torch.float64)
        initial = torch.randn(2, 2, 3, 4, dtype=torch.float64)

        actual, actual_state = layer(
            query, key, value, initial_state=initial, return_state=True
        )
        q = F.normalize(query, dim=-1)
        k = F.normalize(key, dim=-1)
        state = initial
        expected_outputs = []
        for step in range(query.shape[1]):
            key_t = k[:, step]
            query_t = q[:, step]
            value_t = value[:, step]
            projected = (state * key_t.unsqueeze(-2)).sum(dim=-1)
            state = (
                0.95 * (state - projected.unsqueeze(-1) * key_t.unsqueeze(-2))
                + value_t.unsqueeze(-1) * key_t.unsqueeze(-2)
            )
            expected_outputs.append((state * query_t.unsqueeze(-2)).sum(dim=-1))
        expected = torch.stack(expected_outputs, dim=1)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7, rtol=1e-7))
        self.assertTrue(torch.allclose(actual_state, state, atol=1e-7, rtol=1e-7))

    def test_pairwise_cayley_blocks_are_orthogonal(self):
        torch.manual_seed(13)
        layer = BlockCayleyDeltaMemory(2, 8, 3)
        with torch.no_grad():
            layer.rotation_weight.normal_(mean=0.0, std=0.2)
            layer.rotation_bias.normal_(mean=0.0, std=0.5)
        key = F.normalize(torch.randn(4, 5, 2, 8), dim=-1)
        cosine, sine = layer._rotation_coefficients(key)
        orthogonality_error = (cosine.square() + sine.square() - 1.0).abs().max()
        self.assertLessEqual(float(orthogonality_error.detach()), 5e-7)

    def test_exact_overwrite_is_preserved_with_rotation(self):
        torch.manual_seed(14)
        layer = BlockCayleyDeltaMemory(2, 6, 4).double()
        with torch.no_grad():
            layer.rotation_weight.normal_(std=0.3)
            layer.rotation_bias.fill_(0.7)
        query = torch.randn(2, 5, 2, 6, dtype=torch.float64)
        key = torch.randn_like(query)
        value = torch.randn(2, 5, 2, 4, dtype=torch.float64)
        initial = torch.randn(2, 2, 4, 6, dtype=torch.float64)
        _, state = layer(query, key, value, initial_state=initial, return_state=True)
        final_key = F.normalize(key[:, -1], dim=-1)
        retrieved = (state * final_key.unsqueeze(-2)).sum(dim=-1)
        self.assertTrue(torch.allclose(retrieved, value[:, -1], atol=2e-7, rtol=2e-7))

    def test_gradients_reach_inputs_and_learned_rotation_and_gates(self):
        torch.manual_seed(15)
        layer = BlockCayleyDeltaMemory(2, 4, 3).double()
        query = torch.randn(2, 4, 2, 4, dtype=torch.float64, requires_grad=True)
        key = torch.randn_like(query, requires_grad=True)
        value = torch.randn(2, 4, 2, 3, dtype=torch.float64, requires_grad=True)
        initial = torch.randn(2, 2, 3, 4, dtype=torch.float64, requires_grad=True)
        output, state = layer(
            query, key, value, initial_state=initial, return_state=True
        )
        (output.square().mean() + state.square().mean()).backward()
        for tensor in (query, key, value, initial):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(float(tensor.grad.abs().sum()), 0.0)
        for parameter in (
            layer.gate_weight,
            layer.gate_bias,
            layer.rotation_weight,
            layer.rotation_bias,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_gradcheck(self):
        torch.manual_seed(16)
        layer = BlockCayleyDeltaMemory(1, 2, 2).double()
        query = torch.randn(1, 2, 1, 2, dtype=torch.float64, requires_grad=True)
        key = torch.randn(1, 2, 1, 2, dtype=torch.float64, requires_grad=True)
        value = torch.randn(1, 2, 1, 2, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda q, k, v: layer(q, k, v),
                (query, key, value),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )
        )

    def test_long_sequence_remains_finite(self):
        torch.manual_seed(17)
        layer = BlockCayleyDeltaMemory(
            2, 7, 4, alpha_max=0.80, alpha_init=0.75
        )
        query = torch.randn(1, 512, 2, 7)
        key = torch.randn_like(query)
        value = torch.tanh(torch.randn(1, 512, 2, 4))
        output, state = layer(query, key, value, return_state=True)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(state).all())
        # With ||v_t||_2 <= sqrt(value_dim), beta_t < 2 and
        # alpha_t < alpha_max, the recurrence's conservative state bound is:
        # ||S_t||_F <= 2*sqrt(value_dim)/(1-alpha_max).
        bound = 2.0 * math.sqrt(layer.value_dim) / (1.0 - layer.alpha_max)
        self.assertLessEqual(float(state.norm().detach()), bound + 1e-5)

    def test_low_precision_uses_fp32_memory_accumulator(self):
        layer = BlockCayleyDeltaMemory(2, 7, 4)
        query = torch.randn(1, 5, 2, 7, dtype=torch.float16)
        key = torch.randn_like(query)
        value = torch.randn(1, 5, 2, 4, dtype=torch.float16)
        output, state = layer(query, key, value, return_state=True)
        self.assertEqual(output.dtype, torch.float16)
        self.assertEqual(state.dtype, torch.float32)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(state).all())

    def test_nonfinite_keys_are_not_silently_replaced_by_fallback(self):
        layer = BlockCayleyDeltaMemory(1, 2, 2)
        query = torch.ones(1, 1, 1, 2)
        key = torch.tensor([[[[float("nan"), 1.0]]]])
        value = torch.ones(1, 1, 1, 2)
        output = layer(query, key, value)
        self.assertFalse(bool(torch.isfinite(output).all()))

    def test_large_finite_vectors_normalize_without_overflow(self):
        layer = BlockCayleyDeltaMemory(1, 2, 2)
        query = torch.full((1, 1, 1, 2), 1e30)
        key = torch.full_like(query, -1e30)
        value = torch.ones(1, 1, 1, 2)
        output, state = layer(query, key, value, return_state=True)
        self.assertTrue(bool(torch.isfinite(output).all()))
        self.assertTrue(bool(torch.isfinite(state).all()))

    def test_empty_sequence_and_zero_key_fallback(self):
        layer = BlockCayleyDeltaMemory(1, 3, 2)
        query = torch.empty(2, 0, 1, 3)
        key = torch.empty_like(query)
        value = torch.empty(2, 0, 1, 2)
        output, state = layer(query, key, value, return_state=True)
        self.assertEqual(tuple(output.shape), (2, 0, 1, 2))
        self.assertEqual(tuple(state.shape), (2, 1, 2, 3))

        zero = torch.zeros(1, 2, 1, 3)
        values = torch.ones(1, 2, 1, 2)
        result = layer(zero, zero, values)
        self.assertTrue(torch.isfinite(result).all())

    def test_debug_checks_reject_nonfinite_and_zero_vectors(self):
        layer = BlockCayleyDeltaMemory(1, 2, 2, debug_checks=True)
        query = torch.zeros(1, 1, 1, 2)
        key = torch.ones_like(query)
        value = torch.ones(1, 1, 1, 2)
        with self.assertRaises(ValueError):
            layer(query, key, value)
        query = torch.ones_like(query)
        key = torch.full_like(key, float("nan"))
        with self.assertRaises(ValueError):
            layer(query, key, value)

    def test_rejects_wrong_shapes_and_state(self):
        layer = BlockCayleyDeltaMemory(2, 4, 3)
        query = torch.randn(1, 2, 2, 4)
        key = torch.randn_like(query)
        value = torch.randn(1, 2, 2, 3)
        with self.assertRaises(ValueError):
            layer(query.squeeze(0), key.squeeze(0), value.squeeze(0))
        with self.assertRaises(ValueError):
            layer(query, key, value, initial_state=torch.zeros(1, 2, 3, 5))


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QMiniLDLBlockTests(unittest.TestCase):
    def test_block_forward_backward_and_state(self):
        torch.manual_seed(21)
        block = QMiniLDLBlock(24, 3, 4, 5, dropout=0.0)
        hidden = torch.randn(2, 8, 24, requires_grad=True)
        output, state = block(hidden, return_state=True)
        self.assertEqual(tuple(output.shape), (2, 8, 24))
        self.assertEqual(tuple(state.shape), (2, 3, 5, 4))
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertIsNotNone(block.memory.rotation_bias.grad)

    def test_block_is_causal_across_sequence_positions(self):
        torch.manual_seed(22)
        block = QMiniLDLBlock(16, 2, 4, 4, dropout=0.0).eval()
        hidden_a = torch.randn(1, 6, 16)
        hidden_b = hidden_a.clone()
        hidden_b[:, 5, :] += 10.0
        output_a = block(hidden_a)
        output_b = block(hidden_b)
        self.assertTrue(torch.allclose(output_a[:, :5], output_b[:, :5], atol=1e-6, rtol=1e-6))
        self.assertFalse(torch.allclose(output_a[:, 5], output_b[:, 5]))

    def test_block_rejects_wrong_input_shape(self):
        block = QMiniLDLBlock(16, 2, 4, 4)
        with self.assertRaises(ValueError):
            block(torch.randn(2, 5, 15))


if __name__ == "__main__":
    unittest.main()
