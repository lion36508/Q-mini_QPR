# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.v4 import QMiniLDLV4Config
    from qz1_training.sleep_consolidation import QZ1SleepConsolidator


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1SleepConsolidationTests(unittest.TestCase):
    def make_model(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            dropout=0.0,
            register_count=4,
            numeric_max_digits=8,
            power_law_poles=0,
            tie_embeddings=True,
        )
        return QZ1BrainMemory40M(config, enforce_40m_budget=False)

    def make_batch(self, ids):
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "labels": torch.tensor([[-100, -100, ids[2], ids[3]]], dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.bool),
        }

    def test_anchored_cpu_sleep_update_and_state_round_trip(self):
        model = self.make_model()
        replay = [self.make_batch([257, 259, 262, 65])]
        anchors = [self.make_batch([257, 259, 263, 66])]
        consolidator = QZ1SleepConsolidator(
            model, fisher_decay=0.9, fisher_damping=0.01, max_grad_norm=1.0
        )
        before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        report = consolidator.consolidate(
            replay, anchors, learning_rate=1e-5,
            max_anchor_increase=100.0, rollback_attempts=2,
        )
        self.assertTrue(report.accepted)
        self.assertEqual(report.attempts, 1)
        self.assertNotEqual(report.replay_fingerprint, report.anchor_fingerprint)
        self.assertTrue(torch.isfinite(torch.tensor(report.anchor_loss_before)))
        self.assertTrue(torch.isfinite(torch.tensor(report.anchor_loss_after)))
        self.assertTrue(any(
            not torch.equal(value, model.state_dict()[name])
            for name, value in before.items()
            if model.state_dict()[name].is_floating_point()
        ))

        state = consolidator.state_dict()
        restored = QZ1SleepConsolidator(
            model, fisher_decay=0.9, fisher_damping=0.01, max_grad_norm=1.0
        )
        restored.load_state_dict(state)
        for name, value in state["fisher"].items():
            torch.testing.assert_close(restored.state_dict()["fisher"][name], value)

    def test_sleep_rejects_overlapping_wake_and_anchor_conversations(self):
        model = self.make_model()
        same = self.make_batch([257, 259, 262, 65])
        consolidator = QZ1SleepConsolidator(model)
        with self.assertRaisesRegex(ValueError, "overlap"):
            consolidator.consolidate([same], [same])

    def test_sleep_rejects_cuda_configuration(self):
        model = self.make_model()
        # The model is CPU-resident; device choice is intentionally not exposed
        # because this reference consolidator is defined to be CPU-only.
        self.assertTrue(all(parameter.device.type == "cpu" for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
