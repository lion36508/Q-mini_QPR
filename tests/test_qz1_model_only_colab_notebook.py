# SPDX-License-Identifier: Apache-2.0
"""Contract checks for the standalone QZ1 model-only Google Drive builder."""
from __future__ import annotations

import json
from pathlib import Path
import unittest


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "colab"
    / "QZ1-Advanced-Model-Only-Drive.ipynb"
)
EXPECTED_SOURCE_COMMIT = "d5afa11530df799743046da686926efd472d72b7"


class QZ1ModelOnlyDriveNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.code_cells = [
            "".join(cell.get("source", []))
            for cell in cls.payload.get("cells", [])
            if cell.get("cell_type") == "code"
        ]

    def test_notebook_has_one_valid_executable_build_cell(self):
        self.assertEqual(self.payload.get("nbformat"), 4)
        self.assertEqual(len(self.code_cells), 1)
        compile(self.code_cells[0], str(NOTEBOOK), "exec")

    def test_drive_folders_are_created_before_source_checkout(self):
        source = self.code_cells[0]
        mount = source.index('drive.mount("/content/drive")')
        create = source.index("path.mkdir(parents=True, exist_ok=True)")
        clone = source.index('"git", "clone"')
        self.assertLess(mount, create)
        self.assertLess(create, clone)
        self.assertIn("QZ1-Advanced-Fresh-Model-FullSource", source)
        self.assertIn("preserved_legacy_root", source)
        self.assertIn("QZ1-Advanced-Fresh-Model", source)
        self.assertIn("QZ1-Advanced-40M-Model", source)
        self.assertIn("model_build_status.json", source)

    def test_builder_is_pinned_and_model_only(self):
        source = self.code_cells[0]
        self.assertIn(EXPECTED_SOURCE_COMMIT, source)
        self.assertIn("feat/qz1-complete-model-only-drive", source)
        self.assertIn("build_qz1_40m_package.py", source)
        self.assertIn("upgrade_qz1_40m_advanced_package.py", source)
        self.assertIn("initialized_not_trained", source)
        self.assertIn("training_started", source)
        self.assertNotIn("import_tinystories_english.py", source)
        self.assertNotIn("import_oasst1_english.py", source)
        self.assertNotIn("RUN_GPU_TRAINING", source)
        self.assertNotIn("subprocess.run(command", source)

    def test_final_package_requires_weights_sources_archive_and_integrity(self):
        source = self.code_cells[0]
        for value in (
            "initial_checkpoint.pt",
            "advanced_initial_checkpoint.pt",
            "advanced_config.json",
            "tokenizer.json",
            "SHA256SUMS",
            "SOURCE_BUNDLE.md",
            "source_snapshot/src/qz1_training/workspace.py",
            "source_snapshot/scripts/train_qz1_advanced_language.py",
            "source_snapshot/pyproject.toml",
            "verify_package_integrity",
            "verify_workspace_binding",
            "QZ1 ADVANCED MODEL PACKAGE CREATED AND VERIFIED IN GOOGLE DRIVE",
        ):
            with self.subTest(required=value):
                self.assertIn(value, source)


if __name__ == "__main__":
    unittest.main()
