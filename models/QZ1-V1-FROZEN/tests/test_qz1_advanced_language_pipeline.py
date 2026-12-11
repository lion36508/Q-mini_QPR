# SPDX-License-Identifier: Apache-2.0
"""Tests for the resumable, provenance-locked QZ1 language pipeline."""
from __future__ import annotations

import hashlib
import json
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
pipeline = None
if torch is not None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_qz1_advanced_language_pipeline as pipeline
    finally:
        sys.path.pop(0)


@unittest.skipIf(torch is None, "optional PyTorch training extra is not installed")
class QZ1AdvancedLanguagePipelineTests(unittest.TestCase):
    def write_json(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def sha(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def test_pretraining_manifest_checks_hash_bytes_and_source_disjointness(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data" / "english_pretraining"
            data.mkdir(parents=True)
            train = b"approved train source " * 40
            validation = b"independent validation source " * 40
            (data / "train.bin").write_bytes(train)
            (data / "validation.bin").write_bytes(validation)
            self.write_json(data / "pretraining_manifest.json", {
                "format": "qz1-byte-pretraining-manifest-v1",
                "status": "approved",
                "source": "Example English text corpus",
                "license": "CC0-1.0",
                "revision": "immutable-dataset-commit",
                "encoding": "UTF-8 raw byte IDs 0..255; one byte per token",
                "token_unit": "utf8_byte",
                "vocab_size": 272,
                "train_file": "train.bin",
                "train_tokens": len(train),
                "train_sha256": self.sha(train),
                "train_sources": [{
                    "relative_name": "part-a.txt",
                    "sha256": self.sha(b"train-source"),
                }],
                "validation_file": "validation.bin",
                "validation_tokens": len(validation),
                "validation_sha256": self.sha(validation),
                "validation_sources": [{
                    "relative_name": "part-b.txt",
                    "sha256": self.sha(b"validation-source"),
                }],
            })
            report = pipeline._approved_pretraining_data(root)
            self.assertEqual(report["revision"], "immutable-dataset-commit")
            self.assertEqual(Path(report["train_file"]).read_bytes(), train)

            manifest = json.loads((data / "pretraining_manifest.json").read_text())
            manifest["token_unit"] = "bpe"
            self.write_json(data / "pretraining_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "raw UTF-8 byte"):
                pipeline._approved_pretraining_data(root)
            manifest["token_unit"] = "utf8_byte"
            manifest["validation_sources"][0]["sha256"] = manifest["train_sources"][0]["sha256"]
            self.write_json(data / "pretraining_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "overlap"):
                pipeline._approved_pretraining_data(root)

    def test_pretraining_rejects_pending_approval_and_sha_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data" / "english_pretraining"
            data.mkdir(parents=True)
            train, validation = b"a" * 600, b"b" * 600
            (data / "train.bin").write_bytes(train)
            (data / "validation.bin").write_bytes(validation)
            manifest = {
                "format": "qz1-byte-pretraining-manifest-v1",
                "status": "pending_review",
                "source": "source",
                "license": "CC0-1.0",
                "revision": "revision",
                "encoding": "UTF-8 raw byte IDs 0..255; one byte per token",
                "token_unit": "utf8_byte",
                "vocab_size": 272,
                "train_file": "train.bin",
                "train_tokens": len(train),
                "train_sha256": self.sha(train),
                "train_sources": [{"relative_name": "a.txt", "sha256": self.sha(b"a")}],
                "validation_file": "validation.bin",
                "validation_tokens": len(validation),
                "validation_sha256": self.sha(validation),
                "validation_sources": [{"relative_name": "b.txt", "sha256": self.sha(b"b")}],
            }
            self.write_json(data / "pretraining_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "not approved"):
                pipeline._approved_pretraining_data(root)
            manifest["status"] = "approved"
            manifest["train_sha256"] = "0" * 64
            self.write_json(data / "pretraining_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                pipeline._approved_pretraining_data(root)

    def test_conversation_manifest_requires_matching_pinned_revision_and_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            train = b'{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}\n'
            validation = b'{"messages":[{"role":"user","content":"goodbye"},{"role":"assistant","content":"see you"}]}\n'
            (data / "oasst1-en-train.jsonl").write_bytes(train)
            (data / "oasst1-en-validation.jsonl").write_bytes(validation)
            common = {
                "source": "https://huggingface.co/datasets/OpenAssistant/oasst1",
                "license": "Apache-2.0",
                "version": "oasst1@immutable-commit",
            }
            self.write_json(data / "dataset_manifest.json", {
                "format": "qz1-dataset-manifest-v1",
                "status": "approved",
                "datasets": [
                    {"file": "oasst1-en-train.jsonl", **common, "split": "train", "sha256": self.sha(train)},
                    {"file": "oasst1-en-validation.jsonl", **common, "split": "validation", "sha256": self.sha(validation)},
                ],
            })
            selected = pipeline._approved_conversation_data(root)
            self.assertEqual(Path(selected["train"]).read_bytes(), train)
            manifest = json.loads((data / "dataset_manifest.json").read_text())
            manifest["datasets"][1]["version"] = "oasst1@different-commit"
            self.write_json(data / "dataset_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "pinned dataset revision"):
                pipeline._approved_conversation_data(root)

    def test_workspace_file_resolution_rejects_escape_and_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inside = root / "data"
            inside.mkdir()
            good = inside / "ok.txt"
            good.write_text("safe", encoding="utf-8")
            self.assertEqual(pipeline._safe_workspace_file(inside, "ok.txt", "test"), good.resolve())
            with self.assertRaisesRegex(ValueError, "relative path"):
                pipeline._safe_workspace_file(inside, "../escape.txt", "test")
            outside = root / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            link = inside / "linked.txt"
            try:
                link.symlink_to(outside)
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            with self.assertRaisesRegex(ValueError, "symlinks"):
                pipeline._safe_workspace_file(inside, "linked.txt", "test")

    def test_pipeline_device_selection_prefers_cuda_and_supports_cpu(self):
        self.assertEqual(pipeline._select_device("cpu").type, "cpu")
        if torch.cuda.is_available():
            self.assertEqual(pipeline._select_device("auto").type, "cuda")
            self.assertEqual(pipeline._select_device("cuda").type, "cuda")
        else:
            self.assertEqual(pipeline._select_device("auto").type, "cpu")
            with self.assertRaises(RuntimeError):
                pipeline._select_device("cuda")

    def test_conversation_cannot_be_promoted_without_stage_zero(self):
        manifest = {
            "advanced_integration": {
                "training_history": [
                    {"stage": "conversation", "step": 500},
                ]
            }
        }
        with self.assertRaisesRegex(ValueError, "without its required Stage-0"):
            pipeline._promoted_stages(manifest)

    def test_promoted_stage_history_is_read_from_manifest(self):
        manifest = {
            "advanced_integration": {
                "training_history": [
                    {"stage": "pretrain", "step": 1000},
                    {"stage": "conversation", "step": 500},
                    {"stage": "cognitive", "step": 50},
                ]
            }
        }
        self.assertEqual(
            pipeline._promoted_stages(manifest),
            {"pretrain", "conversation"},
        )


if __name__ == "__main__":
    unittest.main()
