# SPDX-License-Identifier: Apache-2.0
"""Focused tests for advanced verified cognitive/ALU trace training."""
from __future__ import annotations

import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.advanced_brain_40m import QZ1AdvancedBrain40M
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.v4 import QMiniLDLV4Config
    from qz1_training.alu_traces import verify_cognitive_trace_record
    import train_qz1_advanced_cognitive_traces as cognitive


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1AdvancedCognitiveTraceTests(unittest.TestCase):
    def small_model(self):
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
        return QZ1AdvancedBrain40M(
            QZ1BrainMemory40M(config, enforce_40m_budget=False),
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )

    def verified_trace(self):
        return verify_cognitive_trace_record({
            "input_ids": [257, 267, 263, 258],
            "initial_registers": [2, 3, None, None],
            "actions": [
                {"position": 0, "action": "THINK"},
                {
                    "position": 1,
                    "action": "CALL_ALU",
                    "opcode": "ADD",
                    "src1": 0,
                    "src2": 1,
                    "dst": 2,
                    "expected_result": 5,
                },
                {"position": 3, "action": "EMIT"},
            ],
        }, register_count=4)

    def test_teacher_forced_alu_result_is_injected_into_advanced_state(self):
        model = self.small_model()
        trace = self.verified_trace()
        outputs = cognitive._forward_trace(
            model, trace, device=torch.device("cpu"), precision_dtype=None
        )
        self.assertEqual(sum(item.logits.shape[1] for item in outputs), len(trace.input_ids))
        self.assertTrue(all(torch.isfinite(item.logits).all() for item in outputs))
        self.assertEqual(len(trace.alu_events), 1)
        self.assertEqual(trace.alu_events[0].result, 5)

    def test_only_controller_and_exact_number_encoder_receive_gradients_by_default(self):
        model = self.small_model()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.base.controller.parameters():
            parameter.requires_grad_(True)
        for parameter in model.base.number_encoder.parameters():
            parameter.requires_grad_(True)

        trace = self.verified_trace()
        outputs = cognitive._forward_trace(
            model, trace, device=torch.device("cpu"), precision_dtype=None
        )
        loss, metrics = cognitive._trace_loss(
            outputs, trace, device=torch.device("cpu"), language_weight=0.0
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(metrics["verified_alu_calls"], 1)
        loss.backward()
        self.assertIsNotNone(model.base.controller.action_head.weight.grad)
        self.assertIsNotNone(model.base.number_encoder.digit_embedding.weight.grad)
        self.assertIsNone(model.base.core.token_embedding.weight.grad)
        self.assertIsNone(model.sparse_memory.router.weight.grad)

    def test_eval_reports_all_controller_fields(self):
        model = self.small_model()
        trace = self.verified_trace()
        result = cognitive._evaluate(
            model, [trace], device=torch.device("cpu"),
            precision_dtype=None, language_weight=0.0,
        )
        self.assertEqual(result["validation_traces"], 1)
        self.assertGreater(result["action_count"], 0)
        self.assertGreater(result["opcode_count"], 0)
        self.assertGreaterEqual(result["macro_field_accuracy"], 0.0)
        self.assertLessEqual(result["macro_field_accuracy"], 1.0)

    def test_cognitive_training_supports_cpu_fallback_and_explicit_cuda(self):
        self.assertEqual(cognitive._select_device("cpu").type, "cpu")
        if torch.cuda.is_available():
            self.assertEqual(cognitive._select_device("auto").type, "cuda")
            self.assertEqual(cognitive._select_device("cuda").type, "cuda")
        else:
            self.assertEqual(cognitive._select_device("auto").type, "cpu")
            with self.assertRaises(RuntimeError):
                cognitive._select_device("cuda")

    def test_cpu_evaluator_sync_copies_cognitive_controller_weights(self):
        training_model = self.small_model()
        evaluation_model = self.small_model()
        with torch.no_grad():
            training_model.base.controller.action_head.weight.add_(0.25)
        cognitive._sync_cpu_evaluator(training_model, evaluation_model)
        self.assertTrue(all(item.device.type == "cpu" for item in evaluation_model.parameters()))
        torch.testing.assert_close(
            evaluation_model.base.controller.action_head.weight,
            training_model.base.controller.action_head.weight.detach().cpu(),
        )

    def test_boolean_alu_feedback_is_rejected_before_injection(self):
        trace = verify_cognitive_trace_record({
            "input_ids": [257, 267, 263],
            "initial_registers": [True, False],
            "actions": [
                {"position": 0, "action": "THINK"},
                {
                    "position": 1,
                    "action": "CALL_ALU",
                    "opcode": "AND",
                    "src1": 0,
                    "src2": 1,
                    "dst": 2,
                    "expected_result": False,
                },
            ],
        }, register_count=4)
        with self.assertRaisesRegex(ValueError, "boolean ALU result"):
            cognitive._forward_trace(
                self.small_model(), trace,
                device=torch.device("cpu"), precision_dtype=None,
            )


if __name__ == "__main__":
    unittest.main()
