# SPDX-License-Identifier: Apache-2.0
"""Smoke tests for the advanced GridWorld policy-training utilities."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

ROOT = Path(__file__).resolve().parents[1]
if torch is not None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import train_qz1_advanced_gridworld as trainer
    finally:
        sys.path.pop(0)
else:
    trainer = None


@unittest.skipIf(torch is None, "optional PyTorch training extra is not installed")
class QZ1GridWorldTrainingUtilityTests(unittest.TestCase):
    def test_cpu_evaluator_sync_keeps_training_model_separate(self):
        training_model = torch.nn.Linear(3, 2)
        evaluation_model = torch.nn.Linear(3, 2)
        with torch.no_grad():
            training_model.weight.add_(0.75)
        trainer._sync_cpu_evaluator(training_model, evaluation_model)
        torch.testing.assert_close(evaluation_model.weight, training_model.weight.detach().cpu())
        self.assertEqual(training_model.weight.device.type, "cpu")
        self.assertEqual(evaluation_model.weight.device.type, "cpu")

    def test_episode_loss_is_finite_and_backpropagates(self):
        log_probs = [
            torch.tensor(-0.7, requires_grad=True),
            torch.tensor(-0.4, requires_grad=True),
            torch.tensor(-0.2, requires_grad=True),
        ]
        entropies = [
            torch.tensor(1.1, requires_grad=True),
            torch.tensor(1.0, requires_grad=True),
            torch.tensor(0.9, requires_grad=True),
        ]
        values = [
            torch.tensor(0.0, requires_grad=True),
            torch.tensor(0.1, requires_grad=True),
            torch.tensor(0.2, requires_grad=True),
        ]
        result = {
            "log_probabilities": log_probs,
            "entropies": entropies,
            "values": values,
            "rewards": [-0.01, -0.01, 1.0],
        }
        loss, returns, predictions = trainer._episode_loss(
            result, discount=0.99, entropy_weight=0.01, value_weight=0.5
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(tuple(returns.shape), (3,))
        self.assertEqual(tuple(predictions.shape), (3,))
        loss.backward()
        self.assertTrue(all(item.grad is not None for item in log_probs))
        self.assertTrue(all(item.grad is not None for item in values))

    def test_neural_updates_reject_cpu_and_require_cuda(self):
        with self.assertRaisesRegex(ValueError, "GPU-only"):
            trainer._select_device("cpu")
        if not torch.cuda.is_available():
            with self.assertRaisesRegex(RuntimeError, "GPU-only policy"):
                trainer._select_device("auto")
            with self.assertRaises(RuntimeError):
                trainer._select_device("cuda")
        else:
            self.assertEqual(trainer._select_device("auto").type, "cuda")
            self.assertEqual(trainer._select_device("cuda").type, "cuda")


if __name__ == "__main__":
    unittest.main()
