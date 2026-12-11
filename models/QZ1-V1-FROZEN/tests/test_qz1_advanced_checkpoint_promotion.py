# SPDX-License-Identifier: Apache-2.0
"""Tests for safe advanced cognitive checkpoint promotion discovery."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

ROOT = Path(__file__).resolve().parents[1]
promoter = None
if torch is not None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import promote_qz1_advanced_checkpoint as promoter
    finally:
        sys.path.pop(0)


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1AdvancedCheckpointPromotionTests(unittest.TestCase):
    def test_cognitive_best_checkpoint_requires_complete_status_and_valid_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoints" / "advanced" / "cognitive-best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"verified-cognitive-best")
            status = {
                "format": "qz1-advanced-cognitive-status-v1",
                "stage": "cognitive",
                "status": "completed",
                "step": 12,
                "best_checkpoint": "checkpoints/advanced/cognitive-best.pt",
                "best_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "best_validation_accuracy": 0.875,
            }
            (root / "advanced_cognitive_status.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            found, payload = promoter._stage_best_checkpoint(root, "cognitive")
            self.assertEqual(found, checkpoint)
            self.assertEqual(payload["best_validation_accuracy"], 0.875)

            status["best_checkpoint_sha256"] = "0" * 64
            (root / "advanced_cognitive_status.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                promoter._stage_best_checkpoint(root, "cognitive")

    def test_replay_best_checkpoint_must_be_accepted_and_hash_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoints" / "advanced" / "replay-best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"replay-candidate")
            status = {
                "format": "qz1-advanced-replay-status-v1",
                "stage": "replay",
                "status": "completed",
                "accepted": True,
                "step": 100,
                "best_checkpoint": "checkpoints/advanced/replay-best.pt",
                "best_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "best_validation_accuracy": 0.6,
            }
            (root / "advanced_replay_status.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            found, payload = promoter._stage_best_checkpoint(root, "replay")
            self.assertEqual(found, checkpoint)
            self.assertEqual(payload["accepted"], True)

            status["accepted"] = False
            (root / "advanced_replay_status.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "completed and accepted"):
                promoter._stage_best_checkpoint(root, "replay")

    def test_cognitive_promotion_rejects_incomplete_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "cognitive-best.pt"
            checkpoint.write_bytes(b"weights")
            status = {
                "format": "qz1-advanced-cognitive-status-v1",
                "stage": "cognitive",
                "status": "training_in_progress",
                "best_checkpoint": "cognitive-best.pt",
                "best_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "best_validation_accuracy": 0.5,
            }
            (root / "advanced_cognitive_status.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "not marked completed"):
                promoter._stage_best_checkpoint(root, "cognitive")


if __name__ == "__main__":
    unittest.main()
