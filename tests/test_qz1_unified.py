# SPDX-License-Identifier: Apache-2.0
"""Tests for the unified Brain + Language computation graph."""

import unittest

try:
    import torch
except ImportError:  # pragma: no cover - exercised on minimal installations
    torch = None

if torch is not None:
    from qmini.core.interface import BrainConfig, SensoryPacket
    from qz1.unified import QZ1UnifiedConfig, QZ1UnifiedModel
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "PyTorch is an optional dependency")
class TestQZ1UnifiedModel(unittest.TestCase):
    def setUp(self):
        brain_config = BrainConfig(
            d_obs=3,
            d_act=2,
            d_vit=2,
            d_alu=4,
            d_model=16,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            enable_neuromod=False,
        )
        language_config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=24,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
        )
        self.model = QZ1UnifiedModel(
            QZ1UnifiedConfig(brain_config, language_config),
            enforce_40m_budget=False,
        )

    def packet(self, batch=2, time=4):
        return SensoryPacket(
            obs=torch.randn(batch, time, 3),
            prev_action=torch.randn(batch, time, 2),
            vitals=torch.randn(batch, time, 2),
            episode_reset=torch.zeros(batch, time, dtype=torch.bool),
        )

    def test_joint_forward_and_loss_reach_both_branches(self):
        input_ids = torch.randint(0, 272, (2, 4))
        output = self.model(input_ids, self.packet(), labels=input_ids)
        self.assertEqual(tuple(output.language.output.logits.shape), (2, 4, 272))
        self.assertEqual(tuple(output.brain.latent_state.shape), (2, 4, 16))
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        self.assertIsNotNone(self.model.text_to_brain[0].weight.grad)
        self.assertIsNotNone(self.model.brain_to_text[0].weight.grad)
        self.assertIsNotNone(self.model.brain.next_obs_head.weight.grad)
        self.assertIsNotNone(self.model.language_model.core.token_embedding.weight.grad)

    def test_state_continues_for_both_components(self):
        ids = torch.randint(0, 272, (2, 3))
        first = self.model(ids, self.packet(time=3))
        second = self.model(ids, self.packet(time=3), memory_state=first.memory_state)
        self.assertEqual(second.memory_state.format, "qz1-unified-state-v1")
        self.assertEqual(
            len(second.memory_state.language.layer_states),
            self.model.language_model.config.num_layers,
        )
        self.assertEqual(
            second.memory_state.brain["format"],
            "qmini-brain-memory-v2",
        )

    def test_misaligned_streams_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "same aligned"):
            self.model(torch.randint(0, 272, (2, 4)), self.packet(time=3))

    def test_invalid_token_ids_are_rejected_before_embedding_lookup(self):
        invalid = torch.tensor([[0, 1, 272, 3], [4, 5, 6, 7]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "input_ids must be in"):
            self.model(invalid, self.packet())

    def test_episode_reset_clears_both_recurrent_branches(self):
        self.model.eval()
        ids = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
        packet = self.packet(batch=2, time=3)
        reset = torch.tensor(
            [[False, False, True], [False, False, True]],
            dtype=torch.bool,
        )
        full_packet = SensoryPacket(
            obs=packet.obs,
            prev_action=packet.prev_action,
            vitals=packet.vitals,
            alu_feedback=packet.alu_feedback,
            episode_reset=reset,
        )
        full = self.model(ids, full_packet)

        isolated_packet = SensoryPacket(
            obs=packet.obs[:, 2:3],
            prev_action=packet.prev_action[:, 2:3],
            vitals=packet.vitals[:, 2:3],
            alu_feedback=(
                packet.alu_feedback[:, 2:3]
                if packet.alu_feedback is not None else None
            ),
            episode_reset=torch.zeros((2, 1), dtype=torch.bool),
        )
        isolated = self.model(ids[:, 2:3], isolated_packet)

        torch.testing.assert_close(
            full.brain.latent_state[:, 2:3],
            isolated.brain.latent_state,
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            full.language.output.logits[:, 2:3],
            isolated.language.output.logits,
            rtol=1e-5,
            atol=1e-6,
        )
        for left, right in zip(
            full.memory_state.language.layer_states,
            isolated.memory_state.language.layer_states,
        ):
            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)

    def test_language_loss_masks_targets_at_episode_boundaries(self):
        ids = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
        packet = self.packet(batch=2, time=3)
        reset = torch.tensor(
            [[False, False, True], [False, False, True]],
            dtype=torch.bool,
        )
        packet = SensoryPacket(
            obs=packet.obs,
            prev_action=packet.prev_action,
            vitals=packet.vitals,
            episode_reset=reset,
        )
        output = self.model(ids, packet, labels=ids)
        expected = torch.nn.functional.cross_entropy(
            output.language.output.logits[:, 0, :],
            ids[:, 1],
        )
        torch.testing.assert_close(
            output.language_loss,
            expected,
            rtol=1e-6,
            atol=1e-7,
        )


if __name__ == "__main__":
    unittest.main()
