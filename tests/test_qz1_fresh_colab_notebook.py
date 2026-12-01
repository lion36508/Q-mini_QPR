# SPDX-License-Identifier: Apache-2.0
"""Static checks for the fresh QZ1 Advanced Google Colab notebook."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "colab" / "QZ1-Advanced-Fresh-Model-Drive.ipynb"
EXPECTED_SOURCE_COMMIT = "c03d3886188377dd35f44c32ad92f4761d103d8b"


class QZ1FreshColabNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cls.code_cells = [
            "".join(cell.get("source", []))
            for cell in cls.notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        ]

    def test_notebook_schema_and_code_cells_are_valid_python(self):
        self.assertEqual(self.notebook.get("nbformat"), 4)
        self.assertEqual(self.notebook.get("metadata", {}).get("kernelspec", {}).get("name"), "python3")
        self.assertGreaterEqual(len(self.code_cells), 3)
        for index, source in enumerate(self.code_cells):
            with self.subTest(cell=index):
                compile(source, f"<qz1-fresh-colab-cell-{index}>", "exec")

    def test_build_uses_pinned_source_and_a_new_drive_root(self):
        build = self.code_cells[0]
        self.assertIn(EXPECTED_SOURCE_COMMIT, build)
        self.assertIn("QZ1-Advanced-Fresh-Model", build)
        self.assertNotIn("/MyDrive/QZ1-40M/", build)
        self.assertIn("verify_package_integrity", build)
        self.assertIn("verify_workspace_binding", build)
        self.assertIn("load_qz1_advanced_package", build)
        self.assertIn("isinstance(smoke.generated_token_ids, tuple)", build)
        self.assertNotIn("isinstance(smoke.generated_token_ids, list)", build)

    def test_optional_oasst_import_does_not_auto_approve(self):
        importer = self.code_cells[1]
        self.assertIn("import_oasst1_english.py", importer)
        self.assertIn('"--revision", "main"', importer)
        self.assertNotIn('"--approve"', importer)

    def test_gpu_training_is_disabled_and_explicitly_requires_cuda(self):
        training = self.code_cells[2]
        self.assertIn("RUN_GPU_TRAINING = False", training)
        self.assertIn("torch.cuda.is_available()", training)
        self.assertIn('"--device", "cuda"', training)
        self.assertIn("pretrain.get(\"status\") != \"approved\"", training)
        self.assertIn("conversations.get(\"status\") != \"approved\"", training)


if __name__ == "__main__":
    unittest.main()
