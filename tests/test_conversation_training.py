# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1_training.conversation_data import collate_conversations
    from qz1.conversation_tokenizer import ByteConversationTokenizer
    from qz1_training.conversation_training import (
        ConversationTrainerConfig,
        QZ1ConversationTrainer,
        evaluate_conversations,
        load_initial_checkpoint,
    )
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1ConversationTrainerTests(unittest.TestCase):
    def make_model(self, seed):
        torch.manual_seed(seed)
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

    def make_batch(self):
        tokenizer = ByteConversationTokenizer()
        short = tokenizer.encode_messages([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ])
        long = tokenizer.encode_messages([
            {"role": "user", "content": "Please explain how recurrent memory helps."},
            {"role": "assistant", "content": "It carries useful information between chunks, while each new conversation starts with a clean state. This keeps context available without making old conversations leak into new ones."},
        ])
        return collate_conversations([short, long]), tokenizer

    def make_trainer(self, model, tokenizer, dataset="dataset-a"):
        return QZ1ConversationTrainer(
            model,
            tokenizer_fingerprint=tokenizer.fingerprint,
            dataset_fingerprint=dataset,
            config=ConversationTrainerConfig(
                chunk_size=8,
                learning_rate=1e-3,
                weight_decay=0.0,
                max_grad_norm=1.0,
            ),
            device="cpu",
        )

    def test_initial_checkpoint_requires_exact_model_and_tokenizer(self):
        from qz1.conversation_tokenizer import ByteConversationTokenizer

        tokenizer = ByteConversationTokenizer()
        source = self.make_model(705)
        payload = {
            "format": "qz1-brain-memory-initial-checkpoint-v1",
            "architecture": "QZ1-Brain-Memory-40M",
            "model_config": asdict(source.config),
            "parameter_count": source.parameter_count(trainable_only=False),
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "trained": False,
            "global_step": 0,
            "model_state": source.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "initial.pt"
            torch.save(payload, path)
            restored = self.make_model(706)
            load_initial_checkpoint(
                restored, path, tokenizer_fingerprint=tokenizer.fingerprint
            )
            for name, tensor in source.state_dict().items():
                torch.testing.assert_close(tensor, restored.state_dict()[name])

            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                load_initial_checkpoint(
                    restored, path, tokenizer_fingerprint="wrong-tokenizer"
                )

    def test_training_batch_rejects_invalid_ids_labels_and_mask_layout(self):
        batch, tokenizer = self.make_batch()
        trainer = self.make_trainer(self.make_model(715), tokenizer)

        invalid_ids = {key: value.clone() for key, value in batch.items()}
        invalid_ids["input_ids"][0, 0] = 272
        with self.assertRaisesRegex(ValueError, "out-of-vocabulary"):
            trainer.train_batch(invalid_ids)

        invalid_labels = {key: value.clone() for key, value in batch.items()}
        invalid_labels["labels"][0, 0] = -2
        with self.assertRaisesRegex(ValueError, "invalid token ID"):
            trainer.train_batch(invalid_labels)

        invalid_mask = {key: value.clone() for key, value in batch.items()}
        invalid_mask["attention_mask"][0] = torch.tensor(
            [False] + [True] * (invalid_mask["attention_mask"].shape[1] - 1)
        )
        with self.assertRaisesRegex(ValueError, "contiguous right-padding"):
            trainer.train_batch(invalid_mask)

    def test_validation_rejects_invalid_token_and_supervised_padding(self):
        model = self.make_model(716)
        bad_ids = {
            "input_ids": torch.tensor([[257, 259, 262, 272]]),
            "labels": torch.tensor([[-100, -100, 262, 72]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.bool),
        }
        with self.assertRaisesRegex(ValueError, "out-of-vocabulary"):
            evaluate_conversations(model, [bad_ids], chunk_size=2, device="cpu")

        bad_padding = {
            "input_ids": torch.tensor([[257, 259, 262, 256]]),
            "labels": torch.tensor([[-100, -100, 262, 72]]),
            "attention_mask": torch.tensor([[True, True, True, False]]),
        }
        with self.assertRaisesRegex(ValueError, "padded positions"):
            evaluate_conversations(model, [bad_padding], chunk_size=2, device="cpu")

    def test_learning_rate_warmup_and_cosine_decay_are_step_deterministic(self):
        batch, tokenizer = self.make_batch()
        model = self.make_model(717)
        trainer = QZ1ConversationTrainer(
            model,
            tokenizer_fingerprint=tokenizer.fingerprint,
            dataset_fingerprint="schedule-test",
            config=ConversationTrainerConfig(
                chunk_size=8,
                learning_rate=1.0,
                weight_decay=0.0,
                max_grad_norm=1.0,
                warmup_steps=2,
                total_steps=4,
                min_learning_rate_ratio=0.1,
            ),
            device="cpu",
        )
        self.assertAlmostEqual(trainer.learning_rate_for_step(1), 0.5)
        self.assertAlmostEqual(trainer.learning_rate_for_step(2), 1.0)
        self.assertAlmostEqual(trainer.learning_rate_for_step(3), 0.55)
        self.assertAlmostEqual(trainer.learning_rate_for_step(4), 0.1)
        self.assertAlmostEqual(trainer.learning_rate_for_step(50), 0.1)
        metrics = trainer.train_batch(batch)
        self.assertEqual(metrics.step, 1)
        self.assertAlmostEqual(metrics.learning_rate, 0.5)

    def test_training_handles_short_rows_and_cross_chunk_state(self):
        batch, tokenizer = self.make_batch()
        model = self.make_model(701)
        trainer = self.make_trainer(model, tokenizer)
        metrics = trainer.train_batch(batch)
        expected_targets = int((
            batch["attention_mask"][:, :-1]
            & batch["attention_mask"][:, 1:]
            & batch["labels"][:, 1:].ne(-100)
        ).sum().item())
        self.assertEqual(metrics.supervised_tokens, expected_targets)
        self.assertGreater(metrics.chunks, 1)
        self.assertEqual(metrics.step, 1)
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)))
        self.assertTrue(torch.isfinite(torch.tensor(metrics.gradient_norm)))

    def test_held_out_validation_counts_targets_without_changing_weights(self):
        batch, tokenizer = self.make_batch()
        model = self.make_model(709)
        before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        metrics = evaluate_conversations(
            model,
            [batch],
            chunk_size=8,
            device="cpu",
        )
        expected_targets = int((
            batch["attention_mask"][:, :-1]
            & batch["attention_mask"][:, 1:]
            & batch["labels"][:, 1:].ne(-100)
        ).sum().item())
        self.assertEqual(metrics.supervised_tokens, expected_targets)
        self.assertEqual(metrics.batches, 1)
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)))
        self.assertTrue(torch.isfinite(torch.tensor(metrics.perplexity)))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_validation_rejects_split_without_assistant_targets(self):
        model = self.make_model(710)
        batch = {
            "input_ids": torch.tensor([[257, 259, 262, 72]]),
            "labels": torch.full((1, 4), -100, dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.bool),
        }
        with self.assertRaisesRegex(ValueError, "no supervised assistant tokens"):
            evaluate_conversations(model, [batch], chunk_size=2, device="cpu")

    def test_checkpoint_round_trip_and_fingerprint_guard(self):
        batch, tokenizer = self.make_batch()
        first_model = self.make_model(702)
        first = self.make_trainer(first_model, tokenizer)
        first.train_batch(batch)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            digest = first.save_checkpoint(path, data_cursor={"epoch": 0, "batch_index": 1})
            self.assertEqual(len(digest), 64)

            second = self.make_trainer(self.make_model(703), tokenizer)
            cursor = second.load_checkpoint(path)
            self.assertEqual(second.step_count, 1)
            self.assertEqual(cursor, {"epoch": 0, "batch_index": 1})

            wrong_data = self.make_trainer(self.make_model(704), tokenizer, dataset="different")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                wrong_data.load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
