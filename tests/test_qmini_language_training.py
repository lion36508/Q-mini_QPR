# SPDX-License-Identifier: Apache-2.0
"""Tests for chunked, environment-separated language bridge training."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qmini.bridge.language_bridge import LanguageBridge
    from qmini.bridge.training import LanguageBridgeTrainer
    from qmini.core.interface import BrainConfig
    from qmini.core.qz1_brain import QZ1CognitiveBrain


def make_pair():
    config = BrainConfig(
        d_obs=8,
        d_act=3,
        d_vit=4,
        d_alu=6,
        d_model=16,
        num_layers=1,
        num_heads=2,
        key_dim=4,
        value_dim=4,
        dropout=0.0,
        enable_neuromod=False,
        enable_multi_pole=False,
        enable_topological=False,
        enable_contact_loop=False,
    )
    brain = QZ1CognitiveBrain(config)
    bridge = LanguageBridge(vocab_size=31, d_obs=8, d_model=16)
    return brain, bridge


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class LanguageBridgeTrainerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def test_chunked_tbptt_trains_language_path_and_masks_conversation_edges(self):
        brain, bridge = make_pair()
        trainer = LanguageBridgeTrainer(
            brain, bridge, chunk_size=3, learning_rate=1e-3, weight_decay=0.0
        )
        tokens = torch.randint(0, 31, (2, 8))
        reset = torch.zeros(2, 8, dtype=torch.bool)
        reset[:, 0] = True
        reset[0, 4] = True

        embedding_before = bridge.token_embedding.weight.detach().clone()
        memory_before = brain.blocks[0].memory.rotation_bias.detach().clone()
        motor_before = brain.motor_head.weight.detach().clone()
        policy_before = brain.executive_policy.action_head.weight.detach().clone()

        report = trainer.train_sequence(tokens, episode_reset=reset)

        self.assertEqual(report.step, 1)
        self.assertEqual(report.chunks, 3)
        self.assertEqual(report.valid_targets, 13)
        self.assertTrue(torch.isfinite(torch.tensor(report.loss)))
        self.assertTrue(torch.isfinite(torch.tensor(report.gradient_norm)))
        self.assertFalse(torch.equal(embedding_before, bridge.token_embedding.weight))
        self.assertFalse(torch.equal(memory_before, brain.blocks[0].memory.rotation_bias))
        self.assertTrue(torch.equal(motor_before, brain.motor_head.weight))
        self.assertTrue(torch.equal(policy_before, brain.executive_policy.action_head.weight))
        self.assertFalse(brain.motor_head.weight.requires_grad)
        self.assertFalse(brain.cognitive_controller.action_head.weight.requires_grad)

    def test_stage_one_rejects_neuromodulation_and_other_later_switches(self):
        config = BrainConfig(
            d_obs=8, d_act=3, d_vit=4, d_alu=6, d_model=16,
            num_layers=1, num_heads=2, key_dim=4, value_dim=4,
            enable_neuromod=True,
        )
        brain = QZ1CognitiveBrain(config)
        bridge = LanguageBridge(31, 8, 16)
        with self.assertRaisesRegex(ValueError, "Stage 1 requires"):
            LanguageBridgeTrainer(brain, bridge)

    def test_padding_is_rejected_instead_of_contaminating_memory(self):
        brain, bridge = make_pair()
        trainer = LanguageBridgeTrainer(brain, bridge, chunk_size=4)
        tokens = torch.randint(0, 31, (2, 6))
        valid = torch.tensor([
            [True, True, True, True, True, True],
            [True, True, True, False, False, False],
        ])
        with self.assertRaisesRegex(ValueError, "does not accept padding"):
            trainer.train_sequence(tokens, valid_mask=valid)
        self.assertEqual(trainer.step_count, 0)

    def test_no_within_episode_targets_is_rejected(self):
        brain, bridge = make_pair()
        trainer = LanguageBridgeTrainer(brain, bridge)
        tokens = torch.randint(0, 31, (1, 4))
        reset = torch.tensor([[True, True, True, True]])
        with self.assertRaisesRegex(ValueError, "no within-episode"):
            trainer.train_sequence(tokens, episode_reset=reset)
        self.assertEqual(trainer.step_count, 0)

    def test_checkpoint_round_trip_and_fingerprint_guards(self):
        brain, bridge = make_pair()
        trainer = LanguageBridgeTrainer(
            brain, bridge, chunk_size=3, learning_rate=1e-3
        )
        tokens = torch.randint(0, 31, (2, 7))
        trainer.train_sequence(tokens)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "stage1.pt"
            trainer.save_checkpoint(
                checkpoint,
                tokenizer_fingerprint="tokenizer-sha",
                dataset_fingerprint="dataset-sha",
            )

            new_brain, new_bridge = make_pair()
            restored = LanguageBridgeTrainer(
                new_brain, new_bridge, chunk_size=3, learning_rate=1e-3
            )
            restored.load_checkpoint(
                checkpoint,
                tokenizer_fingerprint="tokenizer-sha",
                dataset_fingerprint="dataset-sha",
            )
            self.assertEqual(restored.step_count, 1)
            for left, right in zip(
                trainer.brain.state_dict().values(),
                restored.brain.state_dict().values(),
            ):
                self.assertTrue(torch.equal(left, right))
            for left, right in zip(
                trainer.bridge.state_dict().values(),
                restored.bridge.state_dict().values(),
            ):
                self.assertTrue(torch.equal(left, right))

            with self.assertRaisesRegex(ValueError, "dataset fingerprint"):
                restored.load_checkpoint(
                    checkpoint,
                    tokenizer_fingerprint="tokenizer-sha",
                    dataset_fingerprint="wrong-dataset",
                )


if __name__ == "__main__":
    unittest.main()
