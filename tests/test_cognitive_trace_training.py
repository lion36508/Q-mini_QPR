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
    from qz1_training.alu_traces import verify_cognitive_trace_record
    from qz1_training.cognitive import QZ1CognitiveTraceTrainer


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1CognitiveTraceTrainerTests(unittest.TestCase):
    def test_verified_alu_result_is_teacher_forced_and_heads_update(self):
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
        model = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        trace = verify_cognitive_trace_record({
            "input_ids": [257, 259, 262, 65, 66],
            "language_labels": [-100, -100, -100, 65, 66],
            "initial_registers": [2, 3],
            "actions": [
                {
                    "position": 2, "action": "CALL_ALU", "opcode": "ADD",
                    "src1": 0, "src2": 1, "dst": 2, "expected_result": 5,
                },
                {"position": 4, "action": "EMIT"},
            ],
        }, register_count=4)

        core_before = {
            name: value.detach().clone()
            for name, value in model.core.state_dict().items()
        }
        controller_before = {
            name: value.detach().clone()
            for name, value in model.controller.state_dict().items()
        }
        encoder_before = {
            name: value.detach().clone()
            for name, value in model.number_encoder.state_dict().items()
        }
        trainer = QZ1CognitiveTraceTrainer(
            model, learning_rate=1e-3, language_loss_weight=0.1
        )
        metrics = trainer.train_trace(trace)

        self.assertEqual(metrics.step, 1)
        self.assertEqual(metrics.verified_alu_calls, 1)
        self.assertEqual(metrics.supervised_actions, 2)
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)))
        self.assertTrue(any(
            not torch.equal(value, model.controller.state_dict()[name])
            for name, value in controller_before.items()
        ))
        self.assertTrue(any(
            not torch.equal(value, model.number_encoder.state_dict()[name])
            for name, value in encoder_before.items()
        ))
        for name, value in model.core.state_dict().items():
            torch.testing.assert_close(value, core_before[name])

    def test_trainer_rejects_unverified_trace_object(self):
        config = QMiniLDLV4Config(
            vocab_size=272, model_dim=32, num_layers=1, num_heads=2,
            key_dim=8, value_dim=8, ffn_multiplier=2.0, register_count=4,
            numeric_max_digits=8, power_law_poles=0, tie_embeddings=True,
        )
        model = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        trainer = QZ1CognitiveTraceTrainer(model)
        with self.assertRaisesRegex(TypeError, "VerifiedCognitiveTrace"):
            trainer.train_trace({"input_ids": [257, 258]})


if __name__ == "__main__":
    unittest.main()
