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
            model, learning_rate=1e-3, language_loss_weight=0.0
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

    def test_stage2_checkpoint_round_trip_and_dataset_identity_guard(self):
        import tempfile
        from pathlib import Path

        config = QMiniLDLV4Config(
            vocab_size=272, model_dim=32, num_layers=1, num_heads=2,
            key_dim=8, value_dim=8, ffn_multiplier=2.0, register_count=4,
            numeric_max_digits=8, power_law_poles=0, tie_embeddings=True,
        )
        first_model = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        first = QZ1CognitiveTraceTrainer(
            first_model, tokenizer_fingerprint="a" * 64,
            dataset_fingerprint="b" * 64,
        )
        trace = verify_cognitive_trace_record({
            "input_ids": [257, 259, 262, 65, 66],
            "initial_registers": [2, 3],
            "actions": [{
                "position": 2, "action": "CALL_ALU", "opcode": "ADD",
                "src1": 0, "src2": 1, "dst": 2, "expected_result": 5,
            }],
        }, register_count=4)
        first.train_trace(trace)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stage2.pt"
            digest = first.save_checkpoint(
                path, data_cursor={"epoch": 0, "trace_index": 1}
            )
            self.assertEqual(len(digest), 64)

            second_model = QZ1BrainMemory40M(config, enforce_40m_budget=False)
            second = QZ1CognitiveTraceTrainer(
                second_model, tokenizer_fingerprint="a" * 64,
                dataset_fingerprint="b" * 64,
            )
            cursor = second.load_checkpoint(path)
            self.assertEqual(cursor, {"epoch": 0, "trace_index": 1})
            self.assertEqual(second.step_count, 1)
            for name, value in first_model.state_dict().items():
                torch.testing.assert_close(value, second_model.state_dict()[name])

            wrong_data = QZ1CognitiveTraceTrainer(
                QZ1BrainMemory40M(config, enforce_40m_budget=False),
                tokenizer_fingerprint="a" * 64,
                dataset_fingerprint="c" * 64,
            )
            with self.assertRaisesRegex(ValueError, "dataset_fingerprint mismatch"):
                wrong_data.load_checkpoint(path)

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
