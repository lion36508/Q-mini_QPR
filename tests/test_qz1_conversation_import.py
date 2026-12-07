# SPDX-License-Identifier: Apache-2.0
"""Tests for the review-gated, dataset-neutral QZ1 conversation importer."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
try:
    import prepare_qz1_conversation_data as importer
    from qz1_training.conversation_audit import (
        resolve_approved_conversation_splits,
        resolve_approved_dataset,
    )
finally:
    sys.path.pop(0)
    sys.path.pop(0)


class QZ1ConversationImportTests(unittest.TestCase):
    def write_jsonl(self, path: Path, records: list[dict]) -> None:
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )

    def test_pending_custom_chat_can_be_approved_without_rewriting_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "training"
            (workspace / "data").mkdir(parents=True)
            train = root / "human-chat-train.jsonl"
            validation = root / "human-chat-validation.jsonl"
            self.write_jsonl(train, [
                {"messages": [
                    {"role": "user", "content": "Hi, how are you?"},
                    {"role": "assistant", "content": "I'm doing well, thanks."},
                ]},
                {"messages": [
                    {"role": "user", "content": "What did you do today?"},
                    {"role": "assistant", "content": "I spent the day reading."},
                ]},
            ])
            self.write_jsonl(validation, [
                {"messages": [
                    {"role": "user", "content": "Tell me a fun fact."},
                    {"role": "assistant", "content": "Octopuses have three hearts."},
                ]},
            ])
            common = [
                "--train-jsonl", str(train),
                "--validation-jsonl", str(validation),
                "--training-dir", str(workspace),
                "--source", "Curated human casual chat corpus",
                "--license", "CC-BY-4.0",
                "--revision", "dataset-2026-12-01",
            ]
            with patch.object(sys, "argv", ["prepare", *common]):
                self.assertEqual(importer.main(), 0)
            manifest_path = workspace / "data" / "dataset_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "pending_review")
            self.assertFalse(manifest["automatic_pii_or_safety_filtering"])
            staged_train = workspace / "data" / "curated-chat-train.jsonl"
            staged_validation = workspace / "data" / "curated-chat-validation.jsonl"
            before = (staged_train.read_bytes(), staged_validation.read_bytes())

            with self.assertRaisesRegex(ValueError, "must be approved"):
                resolve_approved_conversation_splits(workspace)

            with patch.object(sys, "argv", ["prepare", *common, "--approval", "APPROVE"]):
                self.assertEqual(importer.main(), 0)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "approved")
            self.assertEqual(
                (staged_train.read_bytes(), staged_validation.read_bytes()),
                before,
            )
            result = resolve_approved_conversation_splits(workspace)
            self.assertEqual(result[0], staged_train)
            self.assertEqual(result[1], staged_validation)
            self.assertEqual(result[4], {
                "train_conversations": 2,
                "validation_conversations": 1,
            })

    def test_train_validation_overlap_is_rejected_before_workspace_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "training"
            (workspace / "data").mkdir(parents=True)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            record = {"messages": [
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hello there."},
            ]}
            self.write_jsonl(train, [record])
            self.write_jsonl(validation, [record])
            argv = [
                "prepare",
                "--train-jsonl", str(train),
                "--validation-jsonl", str(validation),
                "--training-dir", str(workspace),
                "--source", "Test corpus",
                "--license", "CC0-1.0",
                "--revision", "test-revision",
            ]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "overlaps training split"):
                    importer.main()
            self.assertFalse((workspace / "data" / "dataset_manifest.json").exists())
            self.assertFalse((workspace / "data" / "curated-chat-train.jsonl").exists())

    def test_approved_conversation_resolver_rejects_internal_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            data = workspace / "data"
            data.mkdir()
            actual = data / "actual.jsonl"
            actual.write_text(
                json.dumps({"messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi"},
                ]}) + "\\n",
                encoding="utf-8",
            )
            alias = data / "alias.jsonl"
            try:
                alias.symlink_to(actual)
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            payload = actual.read_bytes()
            manifest = {
                "format": "qz1-dataset-manifest-v1",
                "status": "approved",
                "datasets": [{
                    "file": "alias.jsonl",
                    "source": "Test corpus",
                    "license": "CC0-1.0",
                    "version": "revision-1",
                    "split": "train",
                    "sha256": __import__("hashlib").sha256(payload).hexdigest(),
                }],
            }
            (data / "dataset_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "cannot contain symlinks"):
                resolve_approved_dataset(
                    workspace, "alias.jsonl", expected_split="train"
                )

    def test_existing_dataset_manifest_is_not_silently_mixed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "training"
            data = workspace / "data"
            data.mkdir(parents=True)
            (data / "dataset_manifest.json").write_text(
                json.dumps({"format": "qz1-dataset-manifest-v1", "status": "pending_review", "datasets": []}),
                encoding="utf-8",
            )
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            sample = {"messages": [
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hi."},
            ]}
            self.write_jsonl(train, [sample])
            self.write_jsonl(validation, [{"messages": [
                {"role": "user", "content": "Goodbye."},
                {"role": "assistant", "content": "See you."},
            ]}])
            argv = [
                "prepare",
                "--train-jsonl", str(train),
                "--validation-jsonl", str(validation),
                "--training-dir", str(workspace),
                "--source", "Test corpus",
                "--license", "CC0-1.0",
                "--revision", "test-revision",
            ]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "not this curated-chat preparation"):
                    importer.main()


if __name__ == "__main__":
    unittest.main()
