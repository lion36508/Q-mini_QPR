# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    import torch.nn.functional as F
    from qz1.language_model import QMiniLDLForCausalLM
else:
    F = None
    QMiniLDLForCausalLM = None


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QMiniLDLForCausalLMTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(91)
        return QMiniLDLForCausalLM(
            vocab_size=41, model_dim=16, num_layers=2, num_heads=2,
            key_dim=4, value_dim=5, dropout=0.0,
        )

    def test_causal_forward_shapes_and_explicit_layer_states(self):
        model = self.make_model()
        tokens = torch.randint(0, 41, (2, 9))
        output = model(tokens, return_states=True)
        self.assertEqual(tuple(output.logits.shape), (2, 9, 41))
        self.assertIsNone(output.loss)
        self.assertEqual(len(output.states), 2)
        self.assertEqual(tuple(output.states[0].shape), (2, 2, 5, 4))
        self.assertEqual(tuple(output.states[1].shape), (2, 2, 5, 4))

    def test_future_tokens_do_not_change_earlier_logits(self):
        model = self.make_model().eval()
        tokens_a = torch.randint(0, 41, (1, 8))
        tokens_b = tokens_a.clone()
        tokens_b[:, 6:] = (tokens_b[:, 6:] + 13) % 41
        logits_a = model(tokens_a).logits
        logits_b = model(tokens_b).logits
        self.assertTrue(torch.allclose(logits_a[:, :6], logits_b[:, :6], atol=1e-6, rtol=1e-6))
        self.assertFalse(torch.allclose(logits_a[:, 6:], logits_b[:, 6:]))

    def test_one_token_shifted_loss_matches_manual_cross_entropy(self):
        model = self.make_model()
        tokens = torch.randint(0, 41, (2, 7))
        labels = tokens.clone()
        labels[0, 3] = -100
        output = model(tokens, labels=labels)
        expected = F.cross_entropy(
            output.logits[:, :-1, :].contiguous().view(-1, 41),
            labels[:, 1:].contiguous().view(-1),
            ignore_index=-100,
        )
        self.assertTrue(torch.allclose(output.loss, expected, atol=1e-7, rtol=1e-7))

    def test_all_ignored_shifted_labels_return_finite_zero_loss(self):
        model = self.make_model()
        tokens = torch.randint(0, 41, (2, 5))
        labels = torch.full_like(tokens, -100)
        output = model(tokens, labels=labels)
        self.assertTrue(torch.isfinite(output.loss))
        self.assertEqual(float(output.loss), 0.0)

    def test_training_gradients_reach_embeddings_memory_and_ffn(self):
        model = self.make_model()
        tokens = torch.randint(0, 41, (2, 6))
        labels = torch.randint(0, 41, (2, 6))
        output = model(tokens, labels=labels, return_states=True)
        output.loss.backward()
        checks = [
            model.token_embedding.weight.grad,
            model.blocks[0].memory.rotation_weight.grad,
            model.blocks[0].memory.gate_weight.grad,
            model.blocks[0].ffn_output.weight.grad,
            model.lm_head.weight.grad,
        ]
        for gradient in checks:
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_tied_output_head_uses_embedding_parameter(self):
        model = self.make_model()
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)
        self.assertEqual(
            model.parameter_count(),
            sum(p.numel() for p in model.parameters() if p.requires_grad),
        )

    def test_chunk_state_continuation_matches_full_sequence(self):
        model = self.make_model().eval()
        tokens = torch.randint(0, 41, (2, 10))
        full = model(tokens, return_states=True)
        first = model(tokens[:, :4], return_states=True)
        second = model(tokens[:, 4:], initial_states=first.states, return_states=True)
        joined = torch.cat((first.logits, second.logits), dim=1)
        self.assertTrue(torch.allclose(joined, full.logits, atol=1e-6, rtol=1e-6))
        for chunk_state, full_state in zip(second.states, full.states):
            self.assertTrue(torch.allclose(chunk_state, full_state, atol=1e-6, rtol=1e-6))

    def test_padding_mask_preserves_logits_and_recurrent_states(self):
        torch.manual_seed(96)
        model = QMiniLDLForCausalLM(
            vocab_size=41, model_dim=16, num_layers=2, num_heads=2,
            key_dim=4, value_dim=5, dropout=0.0, power_law_poles=3,
        ).eval()
        tokens = torch.randint(0, 41, (2, 6))
        mask = torch.tensor([[True, True, True, False, False, False],
                             [True, True, True, True, True, True]])
        padded = model(tokens, attention_mask=mask, return_states=True)
        for row, length in ((0, 3), (1, 6)):
            alone = model(tokens[row:row + 1, :length], return_states=True)
            torch.testing.assert_close(padded.logits[row:row + 1, :length], alone.logits,
                                       atol=3e-6, rtol=3e-6)
            for actual, expected in zip(padded.states, alone.states):
                torch.testing.assert_close(actual[row:row + 1], expected,
                                           atol=3e-6, rtol=3e-6)
            for actual, expected in zip(padded.power_law_states, alone.power_law_states):
                torch.testing.assert_close(actual[row:row + 1], expected,
                                           atol=3e-6, rtol=3e-6)

    def test_fully_padded_batch_rows_are_allowed_and_keep_memory_state(self):
        model = self.make_model().eval()
        prefix_tokens = torch.randint(0, 41, (2, 4))
        prefix = model(prefix_tokens, return_states=True)
        next_tokens = torch.randint(0, 41, (2, 3))
        mask = torch.tensor([[False, False, False], [True, True, False]])
        output = model(
            next_tokens,
            initial_states=prefix.states,
            attention_mask=mask,
            return_states=True,
        )
        self.assertTrue(torch.isfinite(output.logits).all())
        for actual, previous in zip(output.states, prefix.states):
            torch.testing.assert_close(actual[:1], previous[:1], atol=1e-7, rtol=1e-7)
        with self.assertRaisesRegex(ValueError, 'batch must contain at least one valid token'):
            model(next_tokens, attention_mask=torch.zeros_like(mask))

    def test_empty_time_dimension_is_rejected(self):
        model = self.make_model()
        with self.assertRaisesRegex(ValueError, 'time dimension'):
            model(torch.empty((2, 0), dtype=torch.long))

    def test_validates_ids_labels_and_initial_state_count(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model(torch.tensor([[0, 41]]))
        with self.assertRaises(ValueError):
            model(torch.tensor([[0, 1, 2]]), labels=torch.tensor([[0, 1]]))
        with self.assertRaises(ValueError):
            model(torch.tensor([[0, 1]]), initial_states=[None])
        with self.assertRaises(ValueError):
            model(torch.tensor([[0, 1]]), labels=torch.tensor([[0, 41]]))


    def test_power_law_branch_shapes_gradients_and_chunk_continuation(self):
        torch.manual_seed(94)
        model = QMiniLDLForCausalLM(
            vocab_size=41, model_dim=16, num_layers=2, num_heads=2,
            key_dim=4, value_dim=5, dropout=0.0, power_law_poles=4,
        ).eval()
        tokens = torch.randint(0, 41, (2, 9))
        full = model(tokens, return_states=True)
        self.assertEqual(len(full.power_law_states), 2)
        self.assertEqual(tuple(full.power_law_states[0].shape), (2, 4, 2, 5, 4))

        first = model(tokens[:, :4], return_states=True)
        second = model(
            tokens[:, 4:],
            initial_states=first.states,
            initial_power_law_states=first.power_law_states,
            return_states=True,
        )
        joined = torch.cat((first.logits, second.logits), dim=1)
        self.assertTrue(torch.allclose(joined, full.logits, atol=3e-6, rtol=3e-6))
        for actual, expected in zip(second.power_law_states, full.power_law_states):
            self.assertTrue(torch.allclose(actual, expected, atol=3e-6, rtol=3e-6))

        model.train()
        train_output = model(tokens, labels=tokens, return_states=True)
        train_output.loss.backward()
        parameter = model.blocks[0].power_law_memory.gamma_projection.weight
        self.assertIsNotNone(parameter.grad)
        self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_power_law_state_rejected_when_branch_disabled(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model(
                torch.tensor([[1, 2]]),
                initial_power_law_states=[None, None],
            )

    def test_requires_two_tokens_for_shifted_loss(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model(torch.tensor([[2]]), labels=torch.tensor([[2]]))


if __name__ == "__main__":
    unittest.main()
