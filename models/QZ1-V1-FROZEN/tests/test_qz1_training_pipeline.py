# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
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
    from scripts.train_qz1_40m_conversations import (
        audit_conversation_splits,
        iter_batches,
        resolve_approved_dataset,
    )
    from qz1.conversation_tokenizer import ByteConversationTokenizer


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1TrainingPipelineTests(unittest.TestCase):
    def make_package(self, root):
        package = Path(root) / "package"
        data = package / "data"
        data.mkdir(parents=True)
        train_content = (
            json.dumps({"messages": [
                {"role": "user", "content": f"Question {index}"},
                {"role": "assistant", "content": f"Answer {index}"},
            ]}) + "\n"
            for index in range(6)
        )
        validation_content = (
            json.dumps({"messages": [
                {"role": "user", "content": f"Validation question {index}"},
                {"role": "assistant", "content": f"Validation answer {index}"},
            ]}) + "\n"
            for index in range(3)
        )
        train_text = "".join(train_content)
        validation_text = "".join(validation_content)
        (data / "train.jsonl").write_text(train_text, encoding="utf-8")
        (data / "validation.jsonl").write_text(validation_text, encoding="utf-8")
        manifest = {
            "format": "qz1-dataset-manifest-v1",
            "status": "approved",
            "datasets": [
                {
                    "file": "train.jsonl",
                    "source": "test fixture",
                    "license": "CC0-1.0",
                    "version": "fixture-v1",
                    "split": "train",
                    "sha256": hashlib.sha256(train_text.encode()).hexdigest(),
                },
                {
                    "file": "validation.jsonl",
                    "source": "test fixture",
                    "license": "CC0-1.0",
                    "version": "fixture-v1",
                    "split": "validation",
                    "sha256": hashlib.sha256(validation_text.encode()).hexdigest(),
                },
            ],
        }
        (data / "dataset_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        return package

    def test_train_and_validation_require_distinct_manifest_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            package = self.make_package(directory)
            train_path, train_hash = resolve_approved_dataset(
                package, "train.jsonl", expected_split="train"
            )
            validation_path, validation_hash = resolve_approved_dataset(
                package, "validation.jsonl", expected_split="validation"
            )
        self.assertNotEqual(train_path, validation_path)
        self.assertNotEqual(train_hash, validation_hash)

    def test_unapproved_wrong_split_and_bad_hash_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            package = self.make_package(directory)
            with self.assertRaisesRegex(ValueError, "split='validation'"):
                resolve_approved_dataset(
                    package, "train.jsonl", expected_split="validation"
                )

            manifest_path = package / "data" / "dataset_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["status"] = "pending"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be 'approved'"):
                resolve_approved_dataset(package, "train.jsonl")

            manifest["status"] = "approved"
            manifest["datasets"][0]["sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                resolve_approved_dataset(package, "train.jsonl")

    def test_dataset_path_cannot_escape_package_data(self):
        with tempfile.TemporaryDirectory() as directory:
            package = self.make_package(directory)
            with self.assertRaisesRegex(ValueError, "canonical relative path"):
                resolve_approved_dataset(package, "../secret.jsonl")

    def test_dataset_paths_reject_absolute_and_noncanonical_names(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.make_package(directory)
            for name in (
                "../secret.jsonl",
                "/etc/passwd",
                "nested\\\\..\\\\secret.jsonl",
                "data/train.jsonl",
                "C:/outside/train.jsonl",
                "",
            ):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "canonical relative path"):
                        resolve_approved_dataset(workspace, name)

    def test_dataset_data_directory_symlink_cannot_escape_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.make_package(root)
            data = workspace / "data"
            outside = root / "outside-data"
            data.rename(outside)
            try:
                data.symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"directory symlinks are unavailable: {exc}")
            with self.assertRaisesRegex(ValueError, "data directory must not be a symlink"):
                resolve_approved_dataset(workspace, "train.jsonl")

    def test_dataset_file_symlink_cannot_escape_data_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.make_package(root)
            outside = root / "outside.jsonl"
            outside.write_text(
                json.dumps({"messages": [
                    {"role": "user", "content": "outside"},
                    {"role": "assistant", "content": "outside"},
                ]}) + "\\n",
                encoding="utf-8",
            )
            train = workspace / "data" / "train.jsonl"
            train.unlink()
            try:
                train.symlink_to(outside)
            except OSError as exc:
                self.skipTest(f"file symlinks are unavailable: {exc}")
            with self.assertRaisesRegex(ValueError, "inside the training workspace data directory"):
                resolve_approved_dataset(workspace, "train.jsonl")

    def test_dataset_manifest_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.make_package(root)
            manifest = workspace / "data" / "dataset_manifest.json"
            outside = root / "outside-manifest.json"
            outside.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
            manifest.unlink()
            try:
                manifest.symlink_to(outside)
            except OSError as exc:
                self.skipTest(f"file symlinks are unavailable: {exc}")
            with self.assertRaisesRegex(ValueError, "dataset manifest must not be a symlink"):
                resolve_approved_dataset(workspace, "train.jsonl")

    def test_workspace_root_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.make_package(root)
            link = root / "workspace-link"
            try:
                link.symlink_to(workspace, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"directory symlinks are unavailable: {exc}")
            with self.assertRaisesRegex(ValueError, "workspace root must not be a symlink"):
                resolve_approved_dataset(link, "train.jsonl")

    def test_expected_split_is_closed_set(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.make_package(directory)
            with self.assertRaisesRegex(ValueError, "exactly 'train' or 'validation'"):
                resolve_approved_dataset(
                    workspace, "train.jsonl", expected_split="test"
                )

    def test_batch_iterator_rejects_invalid_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.make_package(directory)
            path = workspace / "data" / "train.jsonl"
            tokenizer = ByteConversationTokenizer()
            for size in (0, -1, True):
                with self.subTest(batch_size=size):
                    with self.assertRaisesRegex(ValueError, "batch_size"):
                        list(iter_batches(path, tokenizer, size))
            with self.assertRaisesRegex(ValueError, "shuffle_buffer_size"):
                list(iter_batches(
                    path, tokenizer, 2, shuffle_seed=1, shuffle_buffer_size=0
                ))

    def test_split_audit_counts_unique_records_and_rejects_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            package = self.make_package(directory)
            train = package / "data" / "train.jsonl"
            validation = package / "data" / "validation.jsonl"
            counts = audit_conversation_splits(train, validation)
            self.assertEqual(counts, {
                "train_conversations": 6,
                "validation_conversations": 3,
            })

            first_train_record = train.read_text(encoding="utf-8").splitlines()[0]
            validation.write_text(first_train_record + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlaps training split"):
                audit_conversation_splits(train, validation)

    def test_split_audit_rejects_normalized_duplicates_inside_train(self):
        with tempfile.TemporaryDirectory() as directory:
            package = self.make_package(directory)
            train = package / "data" / "train.jsonl"
            first_record = json.loads(train.read_text(encoding="utf-8").splitlines()[0])
            duplicate = {
                "messages": [
                    {"role": item["role"], "content": "  " + item["content"] + "  "}
                    for item in first_record["messages"]
                ]
            }
            train.write_text(
                json.dumps(first_record) + "\n" + json.dumps(duplicate) + "\n",
                encoding="utf-8",
            )
            validation = package / "data" / "validation.jsonl"
            with self.assertRaisesRegex(ValueError, "duplicate training conversation"):
                audit_conversation_splits(train, validation)

    def test_bounded_shuffle_is_deterministic_and_does_not_drop_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            package = self.make_package(directory)
            path = package / "data" / "train.jsonl"
            tokenizer = ByteConversationTokenizer()
            first = list(iter_batches(
                path, tokenizer, 2, shuffle_seed=123, shuffle_buffer_size=3
            ))
            repeated = list(iter_batches(
                path, tokenizer, 2, shuffle_seed=123, shuffle_buffer_size=3
            ))
            changed = list(iter_batches(
                path, tokenizer, 2, shuffle_seed=456, shuffle_buffer_size=3
            ))
        first_ids = [tuple(row.tolist()) for batch in first for row in batch["input_ids"]]
        repeated_ids = [tuple(row.tolist()) for batch in repeated for row in batch["input_ids"]]
        changed_ids = [tuple(row.tolist()) for batch in changed for row in batch["input_ids"]]
        self.assertEqual(first_ids, repeated_ids)
        self.assertEqual(len(first_ids), 6)
        self.assertCountEqual(first_ids, changed_ids)
        self.assertNotEqual(first_ids, changed_ids)


if __name__ == "__main__":
    unittest.main()
