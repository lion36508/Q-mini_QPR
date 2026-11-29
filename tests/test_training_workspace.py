# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.init_qz1_40m_training_workspace import initialize_workspace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1_training.workspace import verify_workspace_binding

class QZ1TrainingWorkspaceTests(unittest.TestCase):
    def make_model_package(self, root):
        model = root / "QZ1-40M-Model"
        model.mkdir()
        manifest = {
            "format": "qz1-model-package-manifest-v1",
            "package_name": "QZ1-Brain-Memory-40M",
            "package_status": "initialized_not_trained",
            "source_revision": "test-revision",
            "tokenizer_fingerprint": "a" * 64,
            "parameter_count": 39_989_240,
            "training_system": {"included": False},
            "components": {"environment": {"included": False}},
        }
        manifest_path = model / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return model, hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    def test_workspace_is_separate_and_contains_only_training_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, model_digest = self.make_model_package(root)
            original_manifest = (model / "manifest.json").read_text(encoding="utf-8")
            workspace = initialize_workspace(
                root / "QZ1-40M-Training", model_package=model
            )

            self.assertTrue((workspace / "data" / "dataset_manifest.json").is_file())
            self.assertTrue((workspace / "training_config.json").is_file())
            dataset_manifest = json.loads(
                (workspace / "data" / "dataset_manifest.json").read_text(encoding="utf-8")
            )
            config = json.loads(
                (workspace / "training_config.json").read_text(encoding="utf-8")
            )
            workspace_manifest = json.loads(
                (workspace / "workspace.json").read_text(encoding="utf-8")
            )
            self.assertEqual(dataset_manifest["status"], "no_training_corpus_supplied")
            self.assertEqual(dataset_manifest["datasets"], [])
            self.assertEqual(config["framework"], "PyTorch")
            self.assertEqual(config["device"], "cpu")
            self.assertEqual(workspace_manifest["model_package_manifest_sha256"], model_digest)
            self.assertFalse((workspace / "initial_checkpoint.pt").exists())
            self.assertEqual(
                (model / "manifest.json").read_text(encoding="utf-8"),
                original_manifest,
            )

    def test_workspace_binding_detects_model_manifest_and_metadata_changes(self):
        if torch is None:
            self.skipTest("optional PyTorch training package is not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, _ = self.make_model_package(root)
            training = initialize_workspace(
                root / "training", model_package=model
            )
            binding = verify_workspace_binding(training, model)
            self.assertEqual(binding["parameter_count"], 39_989_240)

            workspace_file = training / "workspace.json"
            workspace = json.loads(workspace_file.read_text(encoding="utf-8"))
            workspace["parameter_count"] += 1
            workspace_file.write_text(json.dumps(workspace), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not bound to this immutable"):
                verify_workspace_binding(training, model)

    def test_workspace_refuses_overwrite_without_explicit_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, _ = self.make_model_package(root)
            target = root / "training"
            initialize_workspace(target, model_package=model)
            with self.assertRaises(FileExistsError):
                initialize_workspace(target, model_package=model)

    def test_workspace_rejects_symlink_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, _ = self.make_model_package(root)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            try:
                link.symlink_to(real, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("directory symlinks are unavailable on this platform")
            with self.assertRaisesRegex(ValueError, "cannot be a symlink"):
                initialize_workspace(link, model_package=model)

    def test_workspace_rejects_nested_model_and_training_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, _ = self.make_model_package(root)
            with self.assertRaisesRegex(ValueError, "non-nested"):
                initialize_workspace(
                    model / "training", model_package=model
                )

    def test_workspace_overwrite_is_explicit_and_replaces_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, _ = self.make_model_package(root)
            target = root / "training"
            initialize_workspace(target, model_package=model)
            marker = target / "old-marker"
            marker.write_text("old", encoding="utf-8")
            initialize_workspace(target, model_package=model, overwrite=True)
            self.assertFalse(marker.exists())
            self.assertTrue((target / "training_config.json").is_file())
            self.assertFalse(list(root.glob(".training.workspace-*")))


if __name__ == "__main__":
    unittest.main()
