# SPDX-License-Identifier: Apache-2.0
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
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.v4 import QMiniLDLV4Config
    from qz1_training.checkpoints import (
        MODEL_WEIGHTS_FORMAT,
        export_model_weights,
        sha256_file,
    )


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1TrainingCheckpointTests(unittest.TestCase):
    def make_model(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=2,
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

    def test_export_is_atomic_cpu_only_and_contains_weights_not_trainer_state(self):
        model = self.make_model()
        fingerprint = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "latest_model_weights.pt"
            digest = export_model_weights(
                model, target, step=7, tokenizer_fingerprint=fingerprint
            )
            self.assertTrue(target.is_file())
            self.assertEqual(digest, sha256_file(target))
            self.assertEqual(len(digest), 64)
            self.assertFalse(list(Path(directory).glob("*.tmp")))
            payload = torch.load(target, map_location="cpu", weights_only=True)
            self.assertEqual(payload["format"], MODEL_WEIGHTS_FORMAT)
            self.assertEqual(payload["architecture"], "QZ1-Brain-Memory-40M")
            self.assertEqual(payload["step"], 7)
            self.assertEqual(payload["tokenizer_fingerprint"], fingerprint)
            self.assertIn("model_state", payload)
            self.assertNotIn("optimizer_state", payload)
            self.assertNotIn("scheduler_state", payload)
            self.assertNotIn("python_rng_state", payload)
            for value in payload["model_state"].values():
                self.assertEqual(value.device.type, "cpu")

    def test_export_rejects_invalid_step_and_tokenizer_identity(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "weights.pt"
            with self.assertRaisesRegex(ValueError, "positive integer"):
                export_model_weights(
                    model, target, step=0, tokenizer_fingerprint="a" * 64
                )
            with self.assertRaisesRegex(ValueError, "lowercase SHA-256"):
                export_model_weights(
                    model, target, step=1, tokenizer_fingerprint="not-a-hash"
                )
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
