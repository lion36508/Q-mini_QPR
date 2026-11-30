# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for the integrated advanced QZ1 Brain wrapper."""
from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.advanced_brain_40m import (
        CausalBytePatchEncoder,
        QZ1AdvancedBrain40M,
    )
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1AdvancedBrainTests(unittest.TestCase):
    def small_brain(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            register_count=4,
            numeric_max_digits=8,
            power_law_poles=0,
            tie_embeddings=True,
        )
        return QZ1BrainMemory40M(config, enforce_40m_budget=False)

    def test_byte_patch_is_causal_and_preserves_shape(self):
        encoder = CausalBytePatchEncoder(32, vocab_size=272, byte_dim=8)
        tokens = torch.tensor([[65, 66, 67, 68, 69, 70, 256, 71]], dtype=torch.long)
        features = encoder(tokens)
        self.assertEqual(tuple(features.shape), (1, 8, 32))
        self.assertEqual(float(features[:, :4].abs().sum()), 0.0)
        self.assertGreater(float(features[:, 4:6].abs().sum()), 0.0)
        self.assertEqual(float(features[:, 7].abs().sum()), 0.0)

        changed_future = tokens.clone()
        changed_future[:, 7] = 72
        changed_features = encoder(changed_future)
        torch.testing.assert_close(features[:, :7], changed_features[:, :7])

    def test_integrated_brain_runs_all_memory_paths_and_returns_state(self):
        model = QZ1AdvancedBrain40M(
            self.small_brain(),
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )
        token_ids = torch.tensor([
            [257, 65, 66, 67, 68, 69],
            [257, 70, 71, 72, 73, 74],
        ], dtype=torch.long)
        labels = token_ids.clone()
        mask = torch.ones_like(token_ids, dtype=torch.bool)
        state = model.initial_memory_state(2, device="cpu")
        first = model.forward_with_memory_state(
            token_ids, state, labels=labels, attention_mask=mask
        )
        self.assertEqual(tuple(first.output.logits.shape), (2, 6, 272))
        self.assertTrue(torch.isfinite(first.output.loss))
        self.assertEqual(first.memory_state.step, 1)
        self.assertEqual(tuple(first.memory_state.sparse_state.shape), (2, 4, 2, 8, 8))
        self.assertEqual(tuple(first.memory_state.powerlaw_state.shape), (2, 2, 2, 8, 8))
        self.assertEqual(tuple(first.memory_state.hopfield_state.keys.shape), (2, 8, 32))
        self.assertEqual(tuple(first.output.conflict.energy.shape), (2,))
        self.assertEqual(tuple(first.output.plan.plan_state.shape), (2, 32))

        first.output.loss.backward()
        self.assertIsNotNone(model.sparse_memory.router.weight.grad)
        self.assertIsNotNone(model.powerlaw_memory.output_projection.weight.grad)
        self.assertIsNotNone(model.planner.bridge_projection.weight.grad)
        self.assertIsNotNone(model.byte_patch.projection.weight.grad)

        second = model.forward_with_memory_state(
            token_ids, first.memory_state.detach(), labels=labels, attention_mask=mask
        )
        self.assertEqual(second.memory_state.step, 2)
        self.assertTrue(torch.isfinite(second.output.logits).all())

    def test_memory_state_moves_devices_and_resets_without_changing_weights(self):
        model = QZ1AdvancedBrain40M(
            self.small_brain(),
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        state = model.initial_memory_state(1, device="cpu")
        reset = model.reset_memory_state(1, device="cpu")
        self.assertEqual(reset.step, 0)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])
        restored = state.to("cpu")
        self.assertEqual(restored.hopfield_state.keys.shape, state.hopfield_state.keys.shape)
        self.assertEqual(restored.base_state.format, state.base_state.format)


if __name__ == "__main__":
    unittest.main()
