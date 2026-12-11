# SPDX-License-Identifier: Apache-2.0
"""Tests for the verified controller and optional planner predictive objective."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

ROOT = Path(__file__).resolve().parents[1]
cognitive = None
if torch is not None:
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    try:
        import train_qz1_advanced_cognitive_traces as cognitive
        from qz1_training.alu_traces import IGNORE_INDEX, VerifiedCognitiveTrace
    finally:
        sys.path.pop(0)
        sys.path.pop(0)


@unittest.skipIf(torch is None, "optional PyTorch training extra is not installed")
class QZ1AdvancedCognitiveTrainingTests(unittest.TestCase):
    def make_trace(self):
        ignored = (IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX)
        return VerifiedCognitiveTrace(
            input_ids=(257, 65, 66),
            language_labels=ignored,
            action_targets=ignored,
            opcode_targets=ignored,
            src1_targets=ignored,
            src2_targets=ignored,
            dst_targets=ignored,
            alu_events=(SimpleNamespace(result=7),),
            fingerprint="planner-objective-test",
        )

    def make_outputs(self, planner):
        action_logits_1 = torch.zeros(1, 1, 3, requires_grad=True)
        action_logits_2 = torch.zeros(1, 2, 3, requires_grad=True)
        def control(action_logits, time):
            return SimpleNamespace(
                action_logits=action_logits,
                opcode_logits=torch.zeros(1, time, 24, requires_grad=True),
                src1_logits=torch.zeros(1, time, 32, requires_grad=True),
                src2_logits=torch.zeros(1, time, 32, requires_grad=True),
                dst_logits=torch.zeros(1, time, 32, requires_grad=True),
            )
        prefix_state = torch.tensor([[0.1, 0.2, -0.1, 0.4]])
        later_state = torch.tensor([[0.5, -0.2, 0.3, 0.7]])
        first_plan = planner(prefix_state)
        second_plan = planner(later_state)
        first = SimpleNamespace(
            control=control(action_logits_1, 1),
            logits=torch.zeros(1, 1, 272, requires_grad=True),
            plan=SimpleNamespace(plan_state=first_plan),
            hidden_states=prefix_state.unsqueeze(1),
        )
        second = SimpleNamespace(
            control=control(action_logits_2, 2),
            logits=torch.zeros(1, 2, 272, requires_grad=True),
            plan=SimpleNamespace(plan_state=second_plan),
            hidden_states=torch.stack((later_state, later_state + 0.1), dim=1),
        )
        return [first, second]

    def test_planner_prediction_loss_backpropagates_only_when_enabled(self):
        torch.manual_seed(7)
        planner = torch.nn.Linear(4, 4, bias=False)
        outputs = self.make_outputs(planner)
        loss, metrics = cognitive._trace_loss(
            outputs,
            self.make_trace(),
            device=torch.device("cpu"),
            language_weight=0.0,
            planner_weight=0.1,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["planner_prediction_loss"], 0.0)
        self.assertTrue(-1.0 <= metrics["planner_prediction_cosine"] <= 1.0)
        loss.backward()
        self.assertIsNotNone(planner.weight.grad)
        self.assertTrue(bool(torch.isfinite(planner.weight.grad).all()))
        self.assertGreater(float(planner.weight.grad.abs().sum()), 0.0)

    def test_planner_objective_is_zero_by_default_and_has_no_planner_gradient(self):
        planner = torch.nn.Linear(4, 4, bias=False)
        outputs = self.make_outputs(planner)
        loss, metrics = cognitive._trace_loss(
            outputs,
            self.make_trace(),
            device=torch.device("cpu"),
            language_weight=0.0,
        )
        self.assertEqual(metrics["planner_prediction_loss"], 0.0)
        loss.backward()
        self.assertIsNone(planner.weight.grad)

    def test_resume_rejects_an_already_exhausted_incomplete_step_budget(self):
        cognitive._validate_resume_budget(
            step=40, max_steps=50, status="training_in_progress"
        )
        cognitive._validate_resume_budget(
            step=50, max_steps=50, status="completed"
        )
        with self.assertRaisesRegex(ValueError, "increase --max-steps"):
            cognitive._validate_resume_budget(
                step=50, max_steps=50, status="training_in_progress"
            )
        with self.assertRaisesRegex(ValueError, "non-negative integers"):
            cognitive._validate_resume_budget(
                step=True, max_steps=50, status="training_in_progress"
            )

    def test_planner_checkpoint_selection_uses_controller_accuracy_and_prediction_loss(self):
        metrics = {
            "macro_field_accuracy": 0.8,
            "mean_planner_prediction_loss": 1.0,
        }
        joint_score = cognitive._validation_selection_score(
            metrics, planner_enabled=True, planner_weight=0.1
        )
        controller_only_score = cognitive._validation_selection_score(
            metrics, planner_enabled=False, planner_weight=0.0
        )
        self.assertAlmostEqual(joint_score, 0.7)
        self.assertAlmostEqual(controller_only_score, 0.8)
        with self.assertRaisesRegex(ValueError, "planner validation loss"):
            cognitive._validation_selection_score(
                {**metrics, "mean_planner_prediction_loss": float("nan")},
                planner_enabled=True,
                planner_weight=0.1,
            )

    def test_planner_objective_requires_a_future_segment(self):
        planner = torch.nn.Linear(4, 4, bias=False)
        outputs = self.make_outputs(planner)[:1]
        with self.assertRaisesRegex(ValueError, "prefix and a later trace segment"):
            cognitive._trace_loss(
                outputs,
                self.make_trace(),
                device=torch.device("cpu"),
                language_weight=0.0,
                planner_weight=0.1,
            )


if __name__ == "__main__":
    unittest.main()
