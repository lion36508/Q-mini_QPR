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
    from qz1.cognitive import CognitiveAction
    from qz1.cognitive_training import CognitiveTargets
    from qz1.training import QMiniLDLTrainer, TrainerConfig
    from qz1.v4 import QMiniLDLV4, QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QMiniLDLTrainerTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(700)
        config = QMiniLDLV4Config(
            vocab_size=41, model_dim=16, num_layers=1, num_heads=2,
            key_dim=4, value_dim=4, ffn_multiplier=2.0, register_count=8,
        )
        return QMiniLDLV4(config)

    def make_trainer(self, model, *, tokenizer="tok-v1", dataset="data-v1", accumulation=1,
                     require_cognitive_targets=True):
        return QMiniLDLTrainer(
            model,
            TrainerConfig(
                learning_rate=1e-3,
                weight_decay=0.0,
                gradient_accumulation_steps=accumulation,
                scheduler="constant",
                require_cognitive_targets=require_cognitive_targets,
            ),
            tokenizer_fingerprint=tokenizer,
            dataset_fingerprint=dataset,
        )

    def make_batch(self, seed=1):
        generator = torch.Generator().manual_seed(seed)
        tokens = torch.randint(0, 41, (2, 6), generator=generator)
        actions = torch.full((2, 6), int(CognitiveAction.THINK), dtype=torch.long)
        actions[:, 2] = int(CognitiveAction.CALL_ALU)
        opcodes = torch.full((2, 6), -100, dtype=torch.long)
        opcodes[:, 2] = 2
        return {
            "input_ids": tokens,
            "labels": tokens.clone(),
            "cognitive_targets": CognitiveTargets(actions=actions, opcodes=opcodes),
        }

    def test_token_weighted_accumulation_matches_combined_padded_batch(self):
        short = torch.tensor([[1, 4, 5]], dtype=torch.long)
        long = torch.tensor([[2, 8, 10, 3, 4]], dtype=torch.long)
        first = {
            "input_ids": short,
            "labels": short.clone(),
            "attention_mask": torch.ones_like(short, dtype=torch.bool),
        }
        second = {
            "input_ids": long,
            "labels": long.clone(),
            "attention_mask": torch.ones_like(long, dtype=torch.bool),
        }
        combined_batch = {
            "input_ids": torch.tensor([[1, 4, 5, 0, 0], [2, 8, 10, 3, 4]]),
            "labels": torch.tensor([[1, 4, 5, -100, -100], [2, 8, 10, 3, 4]]),
            "attention_mask": torch.tensor([
                [True, True, True, False, False],
                [True, True, True, True, True],
            ]),
        }
        accumulated_model = self.make_model()
        accumulated_trainer = self.make_trainer(
            accumulated_model, accumulation=2, require_cognitive_targets=False
        )
        accumulated_trainer.train([first, second])
        combined_model = self.make_model()
        combined_trainer = self.make_trainer(
            combined_model, accumulation=1, require_cognitive_targets=False
        )
        combined_trainer.train([combined_batch])
        for left, right in zip(accumulated_model.parameters(), combined_model.parameters()):
            torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-6)
        self.assertEqual(accumulated_trainer.tokens_seen, 8)

    def test_each_objective_uses_its_own_support_denominator(self):
        def make_trace(ids, action_positions, opcode_positions, uncertainty_positions, residual_positions):
            length = len(ids)
            actions = torch.full((1, length), -100, dtype=torch.long)
            opcodes = torch.full((1, length), -100, dtype=torch.long)
            src1 = torch.full((1, length), -100, dtype=torch.long)
            src2 = torch.full((1, length), -100, dtype=torch.long)
            dst = torch.full((1, length), -100, dtype=torch.long)
            for position in action_positions:
                actions[0, position] = int(CognitiveAction.THINK)
            for position in opcode_positions:
                opcodes[0, position] = 2
                src1[0, position] = 0
                src2[0, position] = 1
                dst[0, position] = 2
            uncertainty = torch.zeros((1, length), dtype=torch.float32)
            residual = torch.zeros((1, length), dtype=torch.float32)
            uncertainty_mask = torch.zeros((1, length), dtype=torch.bool)
            residual_mask = torch.zeros((1, length), dtype=torch.bool)
            for position in uncertainty_positions:
                uncertainty[0, position] = 0.35
                uncertainty_mask[0, position] = True
            for position in residual_positions:
                residual[0, position] = 0.6
                residual_mask[0, position] = True
            token_ids = torch.tensor([ids], dtype=torch.long)
            return {
                "input_ids": token_ids,
                "labels": token_ids.clone(),
                "attention_mask": torch.ones((1, length), dtype=torch.bool),
                "cognitive_targets": CognitiveTargets(
                    actions=actions, opcodes=opcodes, src1=src1, src2=src2, dst=dst,
                    uncertainty=uncertainty, residual=residual,
                    uncertainty_mask=uncertainty_mask, residual_mask=residual_mask,
                ),
            }

        short = make_trace(
            [1, 4, 5, 6],
            action_positions=[0, 2],
            opcode_positions=[2],
            uncertainty_positions=[1],
            residual_positions=[3],
        )
        long = make_trace(
            [2, 8, 10, 3, 4, 9],
            action_positions=[0, 1, 3, 5],
            opcode_positions=[1, 3],
            uncertainty_positions=[0, 2, 4],
            residual_positions=[2],
        )

        short_time = short["input_ids"].shape[1]
        combined_ids = torch.tensor([
            [1, 4, 5, 6, 0, 0],
            [2, 8, 10, 3, 4, 9],
        ], dtype=torch.long)
        combined_mask = torch.tensor([
            [True, True, True, True, False, False],
            [True, True, True, True, True, True],
        ])
        def pad_target(name, fill):
            first = short["cognitive_targets"]
            second = long["cognitive_targets"]
            left = getattr(first, name)
            right = getattr(second, name)
            if left is None or right is None:
                return None
            return torch.cat((
                torch.nn.functional.pad(left, (0, 6 - short_time), value=fill),
                right,
            ), dim=0)
        combined_targets = CognitiveTargets(
            actions=pad_target("actions", -100),
            opcodes=pad_target("opcodes", -100),
            src1=pad_target("src1", -100),
            src2=pad_target("src2", -100),
            dst=pad_target("dst", -100),
            uncertainty=pad_target("uncertainty", 0.0),
            residual=pad_target("residual", 0.0),
            uncertainty_mask=pad_target("uncertainty_mask", False),
            residual_mask=pad_target("residual_mask", False),
        )
        combined = {
            "input_ids": combined_ids,
            "labels": torch.tensor([
                [1, 4, 5, 6, -100, -100],
                [2, 8, 10, 3, 4, 9],
            ], dtype=torch.long),
            "attention_mask": combined_mask,
            "cognitive_targets": combined_targets,
        }

        accumulated_model = self.make_model()
        accumulated_trainer = self.make_trainer(accumulated_model, accumulation=2)
        accumulated_trainer.train([short, long])

        combined_model = self.make_model()
        combined_trainer = self.make_trainer(combined_model, accumulation=1)
        combined_trainer.train([combined])

        for left, right in zip(accumulated_model.parameters(), combined_model.parameters()):
            torch.testing.assert_close(left, right, atol=3e-6, rtol=3e-6)
        self.assertEqual(accumulated_trainer.tokens_seen, 10)

    def test_gradient_accumulation_and_partial_final_group(self):
        model = self.make_model()
        trainer = self.make_trainer(model, accumulation=2)
        summary = trainer.train([self.make_batch(1), self.make_batch(2), self.make_batch(3)])
        self.assertEqual(summary.batches_processed, 3)
        self.assertEqual(summary.final_step, 2)
        self.assertEqual(summary.tokens_processed, 3 * 2 * 6)
        self.assertTrue(torch.isfinite(torch.tensor(summary.last_metrics.loss)))

    def test_no_implicit_step_limit_and_explicit_max_steps(self):
        model = self.make_model()
        trainer = self.make_trainer(model)
        summary = trainer.train(
            (self.make_batch(seed) for seed in range(10)),
            max_steps=2,
        )
        self.assertEqual(summary.final_step, 2)
        self.assertEqual(summary.batches_processed, 2)

    def test_max_steps_does_not_consume_an_extra_streaming_batch(self):
        trainer = self.make_trainer(self.make_model())
        consumed = []
        def stream():
            for seed in range(10):
                consumed.append(seed)
                yield self.make_batch(seed)
        summary = trainer.train(stream(), max_steps=2)
        self.assertEqual(summary.batches_processed, 2)
        self.assertEqual(consumed, [0, 1])

    def test_cognitive_traces_are_required_by_default(self):
        trainer = self.make_trainer(self.make_model())
        with self.assertRaises(ValueError):
            trainer.train([{
                "input_ids": torch.randint(0, 41, (1, 4)),
                "labels": torch.randint(0, 41, (1, 4)),
            }])

    def test_interrupted_resume_matches_uninterrupted_training_exactly(self):
        # The input stream is deterministic and the checkpoint cursor is owned
        # by the caller. No sampler/RNG variation is introduced by this fixture.
        batches = [self.make_batch(seed) for seed in (21, 22, 23, 24)]

        uninterrupted_model = self.make_model()
        uninterrupted = self.make_trainer(uninterrupted_model, accumulation=2)
        uninterrupted.train(batches)
        uninterrupted_rng = torch.get_rng_state().clone()

        first_model = self.make_model()
        first_trainer = self.make_trainer(first_model, accumulation=2)
        first_summary = first_trainer.train(batches[:2])
        self.assertEqual(first_summary.final_step, 1)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "resume.pt"
            first_trainer.save_checkpoint(
                checkpoint, data_cursor={"next_batch": 2}
            )

            resumed_model = self.make_model()
            resumed = self.make_trainer(resumed_model, accumulation=2)
            cursor = resumed.load_checkpoint(checkpoint)
            self.assertEqual(cursor, {"next_batch": 2})
            resumed.train(batches[cursor["next_batch"]:])

            self.assertEqual(resumed.global_step, uninterrupted.global_step)
            self.assertEqual(resumed.micro_step, uninterrupted.micro_step)
            self.assertEqual(resumed.batches_seen, uninterrupted.batches_seen)
            self.assertEqual(resumed.tokens_seen, uninterrupted.tokens_seen)

            for (name_a, value_a), (name_b, value_b) in zip(
                uninterrupted.model.state_dict().items(),
                resumed.model.state_dict().items(),
            ):
                self.assertEqual(name_a, name_b)
                if isinstance(value_a, torch.Tensor):
                    self.assertTrue(torch.equal(value_a, value_b), name_a)
                else:
                    self.assertEqual(value_a, value_b, name_a)

            def assert_nested_equal(left, right):
                if isinstance(left, torch.Tensor):
                    self.assertIsInstance(right, torch.Tensor)
                    self.assertTrue(torch.equal(left, right))
                elif isinstance(left, dict):
                    self.assertEqual(set(left), set(right))
                    for key in left:
                        assert_nested_equal(left[key], right[key])
                elif isinstance(left, (tuple, list)):
                    self.assertIsInstance(right, type(left))
                    self.assertEqual(len(left), len(right))
                    for left_item, right_item in zip(left, right):
                        assert_nested_equal(left_item, right_item)
                else:
                    self.assertEqual(left, right)

            assert_nested_equal(
                uninterrupted.optimizer.state_dict(),
                resumed.optimizer.state_dict(),
            )
            assert_nested_equal(
                uninterrupted.scheduler.state_dict(),
                resumed.scheduler.state_dict(),
            )
            assert_nested_equal(
                uninterrupted.scaler.state_dict(),
                resumed.scaler.state_dict(),
            )
            self.assertTrue(torch.equal(uninterrupted_rng, torch.get_rng_state()))

    def test_atomic_checkpoint_and_strict_resume(self):
        model_a = self.make_model()
        trainer_a = self.make_trainer(model_a)
        trainer_a.train([self.make_batch(11)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            digest = trainer_a.save_checkpoint(path, data_cursor={"shard": 3, "row": 128})
            self.assertEqual(len(digest), 64)
            self.assertTrue(path.is_file())
            self.assertFalse(any(item.suffix == ".tmp" for item in path.parent.iterdir()))

            model_b = self.make_model()
            trainer_b = self.make_trainer(model_b)
            cursor = trainer_b.load_checkpoint(path)
            self.assertEqual(cursor, {"shard": 3, "row": 128})
            self.assertEqual(trainer_b.global_step, trainer_a.global_step)
            for key, value in trainer_a.model.state_dict().items():
                self.assertTrue(torch.equal(value, trainer_b.model.state_dict()[key]))

    def test_resume_rejects_dataset_or_tokenizer_fingerprint_mismatch(self):
        trainer_a = self.make_trainer(self.make_model())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            trainer_a.save_checkpoint(path)
            wrong_tokenizer = self.make_trainer(self.make_model(), tokenizer="tok-v2")
            with self.assertRaises(ValueError):
                wrong_tokenizer.load_checkpoint(path)

    def test_checkpoint_cursor_must_be_strict_json(self):
        trainer = self.make_trainer(self.make_model())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                trainer.save_checkpoint(Path(directory) / "bad.pt", data_cursor={"bad": float("nan")})
            self.assertFalse((Path(directory) / "bad.pt").exists())

    def test_checkpoint_only_at_optimizer_boundaries(self):
        trainer = self.make_trainer(self.make_model(), accumulation=2)
        trainer._pending_micro_batches = 1
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                trainer.save_checkpoint(Path(directory) / "unsafe.pt")


if __name__ == "__main__":
    unittest.main()
