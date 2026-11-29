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
