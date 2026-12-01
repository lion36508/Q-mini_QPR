# SPDX-License-Identifier: Apache-2.0
"""Tests for the unified Brain + Language computation graph."""

import unittest

try:
    import torch
except ImportError:  # pragma: no cover - exercised on minimal installations
    torch = None

if torch is not None:
    from qmini.core.interface import BrainConfig, SensoryPacket
    from qz1.brain_memory_40m import QZ1BrainMemory40M, QZ1BrainMemoryState
    from qz1.unified import QZ1UnifiedConfig, QZ1UnifiedModel
    from qz1.v4 import QMiniLDLV4Config
    from qz1.powerlaw_memory import PowerLawMultiPoleMemory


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

    def test_future_text_and_sensory_changes_do_not_change_earlier_outputs(self):
        self.model.eval()
        ids = torch.tensor([[11, 12, 13, 14], [21, 22, 23, 24]], dtype=torch.long)
        packet = self.packet(batch=2, time=4)
        changed_ids = ids.clone()
        changed_ids[:, 3] = torch.tensor([31, 32])
        changed_obs = packet.obs.clone()
        changed_obs[:, 3] = changed_obs[:, 3] + 100.0
        changed_packet = SensoryPacket(
            obs=changed_obs,
            prev_action=packet.prev_action,
            vitals=packet.vitals,
        )
        original = self.model(ids, packet)
        changed = self.model(changed_ids, changed_packet)
        torch.testing.assert_close(
            original.brain.latent_state[:, :3],
            changed.brain.latent_state[:, :3],
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            original.language.output.logits[:, :3],
            changed.language.output.logits[:, :3],
            rtol=1e-5,
            atol=1e-6,
        )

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
            episode_reset=torch.ones((2, 1), dtype=torch.bool),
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

    def test_reset_at_chunk_start_clears_incoming_memory(self):
        self.model.eval()
        ids = torch.tensor([[31, 32, 33], [41, 42, 43]], dtype=torch.long)
        packet = self.packet(batch=2, time=3)
        prefix = self.model(
            ids[:, :2],
            SensoryPacket(
                obs=packet.obs[:, :2],
                prev_action=packet.prev_action[:, :2],
                vitals=packet.vitals[:, :2],
            ),
        )
        reset_packet = SensoryPacket(
            obs=packet.obs[:, 2:3],
            prev_action=packet.prev_action[:, 2:3],
            vitals=packet.vitals[:, 2:3],
            episode_reset=torch.ones((2, 1), dtype=torch.bool),
        )
        carried_but_reset = self.model(
            ids[:, 2:3],
            reset_packet,
            memory_state=prefix.memory_state,
        )
        fresh = self.model(
            ids[:, 2:3],
            SensoryPacket(
                obs=packet.obs[:, 2:3],
                prev_action=packet.prev_action[:, 2:3],
                vitals=packet.vitals[:, 2:3],
                episode_reset=torch.ones((2, 1), dtype=torch.bool),
            ),
        )
        torch.testing.assert_close(
            carried_but_reset.language.output.logits,
            fresh.language.output.logits,
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            carried_but_reset.brain.latent_state,
            fresh.brain.latent_state,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_vitals_prediction_in_recurrent_state_is_validated(self):
        ids = torch.randint(0, 272, (2, 3))
        first = self.model(ids, self.packet(time=3))
        corrupted = dict(first.memory_state.brain)
        corrupted["last_pred_next_vit"] = torch.zeros((2, 2), dtype=torch.long)
        bad_state = type(first.memory_state)(
            language=first.memory_state.language,
            brain=corrupted,
        )
        with self.assertRaisesRegex(TypeError, "last_pred_next_vit"):
            self.model(ids, self.packet(time=3), memory_state=bad_state)

    def test_powerlaw_memory_reset_matches_fresh_state(self):
        torch.manual_seed(7)
        memory = PowerLawMultiPoleMemory(
            model_dim=8,
            num_heads=2,
            key_dim=4,
            value_dim=4,
            num_poles=2,
        )
        hidden = torch.randn(2, 3, 8)
        initial = torch.randn(2, 2, 2, 4, 4)
        reset = torch.tensor(
            [[False, True, False], [False, True, False]],
            dtype=torch.bool,
        )
        output, final_state = memory(
            hidden,
            initial_state=initial,
            return_state=True,
            reset_mask=reset,
        )
        fresh_output, fresh_state = memory(
            hidden[:, 1:],
            return_state=True,
        )
        torch.testing.assert_close(
            output[:, 1:],
            fresh_output,
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            final_state,
            fresh_state,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_40m_wrapper_carries_optional_multi_pole_state_and_reads_legacy(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=24,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            power_law_poles=2,
        )
        language = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        ids = torch.randint(0, 272, (2, 3))
        first = language.forward_with_memory_state(ids)
        self.assertEqual(len(first.memory_state.power_law_states), 1)
        self.assertIsNotNone(first.memory_state.power_law_states[0])

        snapshot = first.memory_state.state_dict()
        restored = QZ1BrainMemoryState.from_state_dict(snapshot)
        self.assertEqual(len(restored.power_law_states), 1)

        # Older v2 snapshots omit this optional field and remain readable.
        legacy = dict(snapshot)
        legacy.pop("power_law_states")
        legacy_state = QZ1BrainMemoryState.from_state_dict(legacy)
        self.assertEqual(legacy_state.power_law_states, ())

        next_ids = torch.randint(0, 272, (2, 1))
        reset = torch.ones((2, 1), dtype=torch.bool)
        reset_run = language.forward_with_memory_state(
            next_ids,
            restored,
            episode_reset=reset,
        )
        fresh_run = language.forward_with_memory_state(next_ids)
        torch.testing.assert_close(
            reset_run.output.logits,
            fresh_run.output.logits,
            rtol=1e-5,
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
