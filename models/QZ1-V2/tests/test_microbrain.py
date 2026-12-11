# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from qz1_v2.memory.microbrain import (
    MicrobrainConfig,
    Rank16FastWeightMicrobrain,
)


class Rank16MicrobrainTests(unittest.TestCase):
    def make(self, **kwargs):
        config = MicrobrainConfig(input_dim=12, output_dim=5, **kwargs)
        return Rank16FastWeightMicrobrain(config)

    def test_rank_rejects_non_sixteen_values(self):
        with self.assertRaisesRegex(ValueError, "fixed at 16"):
            MicrobrainConfig(input_dim=12, output_dim=5, rank=8)

    def test_rank_is_fixed_to_sixteen_and_state_is_bounded(self):
        brain = self.make()
        state = brain.init_state(3, "cpu")
        self.assertEqual(brain.rank, 16)
        self.assertEqual(tuple(state.fast_weights.shape), (3, 16, 5))
        self.assertEqual(brain.config.rank, 16)

    def test_read_does_not_mutate_state(self):
        brain = self.make()
        state = brain.init_state(2, "cpu")
        x = torch.randn(2, 12)
        before = state.fast_weights.clone()
        out1 = brain(x, state)
        out2 = brain(x, state)
        torch.testing.assert_close(out1, out2)
        self.assertTrue(torch.equal(before, state.fast_weights))

    def test_observe_updates_state_explicitly(self):
        torch.manual_seed(4101)
        brain = self.make()
        state = brain.init_state(2, "cpu")
        x = torch.randn(2, 12)
        target = torch.randn(2, 5)
        prediction, next_state, diagnostics = brain.observe(x, target, state)
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertFalse(torch.equal(next_state.fast_weights, state.fast_weights))
        self.assertTrue(torch.isfinite(diagnostics["fast_weight_norm"]).all())
        self.assertTrue(torch.equal(state.fast_weights, torch.zeros_like(state.fast_weights)))

    def test_fast_weight_norm_clips_to_configured_bound(self):
        brain = self.make(max_fast_norm=0.2, learning_rate=10.0)
        state = brain.init_state(3, "cpu")
        x = torch.randn(3, 12)
        target = torch.full((3, 5), 100.0)
        _, next_state, _ = brain.observe(x, target, state)
        norms = torch.linalg.vector_norm(next_state.fast_weights, dim=(1, 2))
        self.assertTrue(torch.all(norms <= 0.200001))

    def test_reset_all_or_selected_streams_without_cross_stream_leakage(self):
        torch.manual_seed(4102)
        brain = self.make()
        state = brain.init_state(3, "cpu")
        x = torch.randn(3, 12)
        target = torch.randn(3, 5)
        _, learned, _ = brain.observe(x, target, state)
        mask = torch.tensor([False, True, False])
        reset = brain.reset(learned, mask)
        self.assertTrue(torch.equal(reset.fast_weights[1], torch.zeros_like(reset.fast_weights[1])))
        self.assertTrue(torch.equal(reset.fast_weights[0], learned.fast_weights[0]))
        self.assertTrue(torch.equal(reset.fast_weights[2], learned.fast_weights[2]))
        cleared = brain.reset(learned)
        self.assertTrue(torch.equal(cleared.fast_weights, torch.zeros_like(cleared.fast_weights)))

    def test_streams_are_independent_when_batch_composition_changes(self):
        torch.manual_seed(4103)
        brain = self.make()
        state = brain.init_state(2, "cpu")
        x = torch.randn(2, 12)
        target = torch.randn(2, 5)
        _, together, _ = brain.observe(x, target, state)
        single_state = brain.init_state(1, "cpu")
        _, alone, _ = brain.observe(x[1:2], target[1:2], single_state)
        torch.testing.assert_close(together.fast_weights[1], alone.fast_weights[0])

    def test_gradients_flow_through_slow_model_path(self):
        brain = self.make()
        state = brain.init_state(2, "cpu")
        x = torch.randn(2, 12)
        y = brain(x, state)
        y.square().mean().backward()
        self.assertTrue(all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in brain.parameters()
        ))

    def test_invalid_targets_and_states_fail_closed(self):
        brain = self.make()
        state = brain.init_state(2, "cpu")
        x = torch.randn(2, 12)
        with self.assertRaises(ValueError):
            brain.observe(x, torch.randn(2, 4), state)
        with self.assertRaises(ValueError):
            brain(x, type(state)(torch.full_like(state.fast_weights, float("nan"))))


if __name__ == "__main__":
    unittest.main()
