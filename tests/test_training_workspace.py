# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from scripts.init_qz1_40m_training_workspace import initialize_workspace


class QZ1TrainingWorkspaceTests(unittest.TestCase):
    def test_workspace_is_separate_and_contains_only_training_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "QZ1-40M-Model"
            model.mkdir()
            (model / "manifest.json").write_text("immutable", encoding="utf-8")
            workspace = initialize_workspace(root / "QZ1-40M-Training")

            self.assertTrue((workspace / "data" / "dataset_manifest.json").is_file())
            self.assertTrue((workspace / "training_config.json").is_file())
            manifest = json.loads(
                (workspace / "data" / "dataset_manifest.json").read_text(encoding="utf-8")
            )
            config = json.loads(
                (workspace / "training_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "no_training_corpus_supplied")
            self.assertEqual(manifest["datasets"], [])
            self.assertEqual(config["framework"], "PyTorch")
            self.assertEqual(config["device"], "cpu")
            self.assertFalse((workspace / "initial_checkpoint.pt").exists())
            self.assertEqual((model / "manifest.json").read_text(encoding="utf-8"), "immutable")

    def test_workspace_refuses_overwrite_without_explicit_request(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "training"
            initialize_workspace(target)
            with self.assertRaises(FileExistsError):
                initialize_workspace(target)

    def test_workspace_rejects_symlink_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            try:
                link.symlink_to(real, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("directory symlinks are unavailable on this platform")
            with self.assertRaisesRegex(ValueError, "cannot be a symlink"):
                initialize_workspace(link)

    def test_workspace_overwrite_is_explicit_and_replaces_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "training"
            initialize_workspace(target)
            marker = target / "old-marker"
            marker.write_text("old", encoding="utf-8")
            initialize_workspace(target, overwrite=True)
            self.assertFalse(marker.exists())
            self.assertTrue((target / "training_config.json").is_file())
            self.assertFalse(list(Path(directory).glob(".training.workspace-*")))


if __name__ == "__main__":
    unittest.main()
