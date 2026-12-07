# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for advanced QZ1 language-training data and loss helpers."""
from __future__ import annotations

import hashlib
import random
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
trainer = None
if torch is not None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import train_qz1_advanced_language as trainer
    finally:
        sys.path.pop(0)
    from qz1.advanced_brain_40m import QZ1AdvancedBrain40M
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch training extra is not installed")
class QZ1AdvancedLanguageTrainingTests(unittest.TestCase):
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

    def test_validation_reservoir_is_reproducible_and_samples_beyond_the_prefix(self):
        import json
        from qz1.conversation_tokenizer import ByteConversationTokenizer

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "validation.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                for index in range(300):
                    handle.write(json.dumps({
                        "messages": [
                            {"role": "user", "content": f"question-{index}"},
                            {"role": "assistant", "content": f"answer-{index}"},
                        ]
                    }) + "\\n")

            tokenizer = ByteConversationTokenizer()
            first = trainer._sample_validation_conversations(
                path, tokenizer, sample_size=32, rng=random.Random(1729)
            )
            second = trainer._sample_validation_conversations(
                path, tokenizer, sample_size=32, rng=random.Random(1729)
            )
            decoded = [tokenizer.decode(item["input_ids"]) for item in first]
            decoded_again = [tokenizer.decode(item["input_ids"]) for item in second]
            self.assertEqual(decoded, decoded_again)
            self.assertEqual(len(decoded), 32)
            indices = {
                int(text.split("answer-", 1)[1])
                for text in decoded
                if "answer-" in text
            }
            self.assertEqual(len(indices), 32)
            self.assertTrue(any(index >= 150 for index in indices))

    def test_validation_reservoir_handles_small_splits_and_rejects_bad_limits(self):
        self.assertEqual(
            trainer._reservoir_sample([1, 2, 3], 10, random.Random(7)),
            [1, 2, 3],
        )
        with self.assertRaises(ValueError):
            trainer._reservoir_sample([1, 2], 0, random.Random(7))
        with self.assertRaises(TypeError):
            trainer._reservoir_sample([1, 2], 1, random.Random(7).__class__())

    def test_chunked_language_loss_counts_cross_chunk_targets_and_backpropagates(self):
        model = self.small_model()
        model.train()
        ids = torch.tensor(
            [[257, 65, 66, 67, 68, 69, 70, 71, 72, 73],
             [257, 74, 75, 76, 77, 78, 79, 80, 81, 82]],
            dtype=torch.long,
        )
        batch = {
            "input_ids": ids,
            "labels": ids.clone(),
            "attention_mask": torch.ones_like(ids, dtype=torch.bool),
        }
        loss, count = trainer._loss_for_batch(
            model, batch, device=torch.device("cpu"),
            chunk_size=4, precision_dtype=None,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(count, 2 * (ids.shape[1] - 1))
        loss.backward()
        self.assertIsNotNone(model.base.core.token_embedding.weight.grad)
        self.assertIsNotNone(model.sparse_memory.router.weight.grad)
        self.assertIsNotNone(model.powerlaw_memory.output_projection.weight.grad)

    def test_cpu_evaluator_sync_copies_current_training_weights(self):
        training_model = self.small_model()
        evaluation_model = self.small_model()
        parameter = next(training_model.parameters())
        with torch.no_grad():
            parameter.add_(0.125)
        trainer._sync_cpu_evaluator(training_model, evaluation_model)
        self.assertTrue(all(item.device.type == "cpu" for item in evaluation_model.parameters()))
        for name, value in training_model.state_dict().items():
            other = evaluation_model.state_dict()[name]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(other, value.detach().cpu())

    def test_chunked_loss_rejects_empty_row_in_later_chunk(self):
        model = self.small_model()
        ids = torch.tensor([[257, 65, 66, 67, 256, 256, 256, 256]], dtype=torch.long)
        labels = ids.clone()
        labels[:, 4:] = trainer.IGNORE_INDEX
        mask = torch.tensor([[True, True, True, True, False, False, False, False]])
        with self.assertRaises(ValueError):
            trainer._loss_for_batch(
                model,
                {"input_ids": ids, "labels": labels, "attention_mask": mask},
                device=torch.device("cpu"),
                chunk_size=4,
                precision_dtype=None,
            )

    def test_byte_token_stream_samples_fixed_length_windows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tokens.bin"
            path.write_bytes(bytes(range(256)) * 4)
            stream = trainer.ByteTokenStream(path)
            try:
                batch = stream.sample(
                    batch_size=3,
                    sequence_length=512,
                    rng=__import__("random").Random(7),
                    device=torch.device("cpu"),
                )
                self.assertEqual(tuple(batch["input_ids"].shape), (3, 512))
                self.assertTrue(bool((batch["input_ids"] >= 0).all()))
                self.assertTrue(bool((batch["input_ids"] <= 255).all()))
                self.assertTrue(bool(batch["attention_mask"].all()))
            finally:
                stream.close()

    def test_pretraining_manifest_requires_approval_and_hash_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data" / "english_pretraining"
            root.mkdir(parents=True)
            train = root / "train.bin"
            validation = root / "validation.bin"
            train.write_bytes(b"a" * 1024)
            validation.write_bytes(b"b" * 1024)
            train_sha = hashlib.sha256(train.read_bytes()).hexdigest()
            validation_sha = hashlib.sha256(validation.read_bytes()).hexdigest()
            import json
            manifest = {
                "format": "qz1-byte-pretraining-manifest-v1",
                "status": "approved",
                "source": "test corpus",
                "license": "CC0-1.0",
                "revision": "test-sha",
                "encoding": "UTF-8 raw byte IDs 0..255; one byte per token",
                "token_unit": "utf8_byte",
                "vocab_size": 272,
                "train_file": "train.bin",
                "train_tokens": train.stat().st_size,
                "train_sha256": train_sha,
                "validation_file": "validation.bin",
                "validation_tokens": validation.stat().st_size,
                "validation_sha256": validation_sha,
            }
            (root / "pretraining_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = trainer._pretraining_data(Path(temporary))
            self.assertEqual(result[0], train)
            self.assertEqual(result[1], validation)
            self.assertEqual(len(result[2]), 64)
            manifest["token_unit"] = "bpe"
            (root / "pretraining_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "raw UTF-8 byte"):
                trainer._pretraining_data(Path(temporary))
            manifest["token_unit"] = "utf8_byte"
            manifest["status"] = "pending_review"
            (root / "pretraining_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                trainer._pretraining_data(Path(temporary))

    def test_pretraining_manifest_builder_requires_utf8_and_separate_source_hashes(self):
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "scripts"))
        try:
            from prepare_qz1_english_pretraining import _collect, _write_token_stream
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            train_dir = base / "train"
            validation_dir = base / "validation"
            output_dir = base / "out"
            train_dir.mkdir()
            validation_dir.mkdir()
            (train_dir / "a.txt").write_text("English training sample " * 80, encoding="utf-8")
            (validation_dir / "b.txt").write_text("Different validation sample " * 80, encoding="utf-8")
            train_bytes, train_sha, train_rows = _write_token_stream(
                _collect(train_dir), output_dir / "train.bin", source_root=train_dir
            )
            val_bytes, val_sha, val_rows = _write_token_stream(
                _collect(validation_dir), output_dir / "validation.bin", source_root=validation_dir
            )
            self.assertGreater(train_bytes, 513)
            self.assertGreater(val_bytes, 513)
            self.assertEqual(len(train_sha), 64)
            self.assertEqual(len(val_sha), 64)
            self.assertNotEqual(train_rows[0]["sha256"], val_rows[0]["sha256"])

    def test_generic_pretraining_importer_reuses_and_approves_without_overwrite(self):
        import json
        from unittest.mock import patch

        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import prepare_qz1_english_pretraining as prepare
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            train_dir = base / "train"
            validation_dir = base / "validation"
            output_dir = base / "out"
            train_dir.mkdir()
            validation_dir.mkdir()
            (train_dir / "a.txt").write_text("English training corpus. " * 80, encoding="utf-8")
            (validation_dir / "b.txt").write_text("Held-out validation corpus. " * 80, encoding="utf-8")
            common = [
                "--train-dir", str(train_dir),
                "--validation-dir", str(validation_dir),
                "--output-dir", str(output_dir),
                "--source", "Test source",
                "--license", "CC0-1.0",
                "--revision", "immutable-test-revision",
            ]
            with patch.object(sys, "argv", ["prepare", *common]):
                self.assertEqual(prepare.main(), 0)
            manifest_path = output_dir / "pretraining_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "pending_review")
            self.assertEqual(manifest["token_unit"], "utf8_byte")
            before = {
                name: (output_dir / name).read_bytes()
                for name in ("train.bin", "validation.bin")
            }
            with patch.object(sys, "argv", ["prepare", *common, "--approval", "APPROVE"]):
                self.assertEqual(prepare.main(), 0)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "approved")
            self.assertEqual(
                {name: (output_dir / name).read_bytes() for name in before},
                before,
            )
            (train_dir / "a.txt").write_text("Different changed source. " * 80, encoding="utf-8")
            with patch.object(sys, "argv", ["prepare", *common]):
                with self.assertRaisesRegex(ValueError, "source files differ"):
                    prepare.main()
            self.assertEqual(
                {name: (output_dir / name).read_bytes() for name in before},
                before,
            )

    def test_generic_pretraining_importer_rolls_back_partial_stream_writes(self):
        from unittest.mock import patch

        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import prepare_qz1_english_pretraining as prepare
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            train_dir = base / "train"
            validation_dir = base / "validation"
            output_dir = base / "out"
            train_dir.mkdir()
            validation_dir.mkdir()
            (train_dir / "a.txt").write_text("English training data. " * 80, encoding="utf-8")
            (validation_dir / "b.txt").write_text("Independent validation data. " * 80, encoding="utf-8")
            common = [
                "--train-dir", str(train_dir),
                "--validation-dir", str(validation_dir),
                "--output-dir", str(output_dir),
                "--source", "Rollback test corpus",
                "--license", "CC0-1.0",
                "--revision", "rollback-test-revision",
            ]
            original = prepare._write_token_stream
            calls = {"count": 0}
            def fail_second(files, target, *, source_root):
                calls["count"] += 1
                if calls["count"] == 2:
                    raise OSError("simulated validation stream write failure")
                return original(files, target, source_root=source_root)
            with patch.object(sys, "argv", ["prepare", *common]):
                with patch.object(prepare, "_write_token_stream", side_effect=fail_second):
                    with self.assertRaisesRegex(OSError, "simulated"):
                        prepare.main()
            self.assertFalse((output_dir / "train.bin").exists())
            self.assertFalse((output_dir / "validation.bin").exists())
            self.assertFalse((output_dir / "pretraining_manifest.json").exists())
            self.assertEqual(list(output_dir.iterdir()), [])

    def test_best_checkpoint_requires_status_hash_and_completed_stage(self):
        import json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temporary:
            training = Path(temporary)
            checkpoint = training / "checkpoints" / "advanced" / "pretrain-best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"best-weights")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            status = {
                "format": "qz1-advanced-language-status-v1",
                "stage": "pretrain",
                "status": "completed",
                "best_checkpoint": "checkpoints/advanced/pretrain-best.pt",
                "best_checkpoint_sha256": digest,
                "best_validation_loss": 4.5,
            }
            (training / "advanced_pretrain_status.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            from pathlib import Path
            sys.path.insert(0, str(ROOT / "scripts"))
            try:
                import promote_qz1_advanced_checkpoint as promoter
            finally:
                sys.path.pop(0)
            found, loaded = promoter._stage_best_checkpoint(training, "pretrain")
            self.assertEqual(found, checkpoint)
            self.assertEqual(loaded["best_validation_loss"], 4.5)
            status["best_checkpoint_sha256"] = "0" * 64
            (training / "advanced_pretrain_status.json").write_text(
                json.dumps(status), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                promoter._stage_best_checkpoint(training, "pretrain")

    def test_best_checkpoint_may_precede_final_training_step(self):
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import promote_qz1_advanced_checkpoint as promoter
        finally:
            sys.path.pop(0)
        self.assertEqual(
            promoter._validate_best_checkpoint_step(
                {"step": 40}, {"step": 100}
            ),
            40,
        )
        self.assertEqual(
            promoter._validate_best_checkpoint_step(
                {"step": 100}, {"step": 100}
            ),
            100,
        )
        with self.assertRaisesRegex(ValueError, "later than"):
            promoter._validate_best_checkpoint_step(
                {"step": 101}, {"step": 100}
            )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            promoter._validate_best_checkpoint_step(
                {"step": True}, {"step": 100}
            )

    def test_cpu_precision_is_always_fp32(self):
        precision, dtype = trainer._select_precision(torch.device("cpu"), "auto")
        self.assertEqual(precision, "float32")
        self.assertIsNone(dtype)
        with self.assertRaises(ValueError):
            trainer._select_precision(torch.device("cpu"), "bf16")

    def test_device_selection_uses_cpu_fallback_but_honors_explicit_cuda(self):
        self.assertEqual(trainer._select_device("cpu").type, "cpu")
        if torch.cuda.is_available():
            self.assertEqual(trainer._select_device("auto").type, "cuda")
            self.assertEqual(trainer._select_device("cuda").type, "cuda")
        else:
            self.assertEqual(trainer._select_device("auto").type, "cpu")
            with self.assertRaises(RuntimeError):
                trainer._select_device("cuda")


if __name__ == "__main__":
    unittest.main()
