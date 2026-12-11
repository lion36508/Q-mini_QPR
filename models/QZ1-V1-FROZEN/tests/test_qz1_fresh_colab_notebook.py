# SPDX-License-Identifier: Apache-2.0
"""Static checks for the fresh QZ1 Advanced Google Colab notebook."""
from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "colab" / "QZ1-Advanced-Fresh-Model-Drive.ipynb"
EXPECTED_SOURCE_COMMIT = "0e12cfe6d71ba4106f31f08b6fb0aa9b8eb29955"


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
        self.assertGreaterEqual(len(self.code_cells), 5)
        for index, source in enumerate(self.code_cells):
            with self.subTest(cell=index):
                compile(source, f"<qz1-fresh-colab-cell-{index}>", "exec")

    def test_build_uses_pinned_source_and_a_new_drive_root(self):
        build = self.code_cells[0]
        self.assertIn(EXPECTED_SOURCE_COMMIT, build)
        self.assertIn('SOURCE_BRANCH = "fix/oasst1-safe-existing-import-reuse"', build)
        self.assertIn('"git", "fetch", "--unshallow"', build)
        self.assertIn('"git", "checkout", "--detach", SOURCE_COMMIT', build)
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
        self.assertIn('"--reuse-existing"', importer)
        self.assertNotIn('"--approve"', importer)
        self.assertIn('QZ1_HF_CACHE_DIR', importer)
        self.assertIn('capture_output=True, text=True', importer)
        self.assertIn('result.stderr', importer)
        self.assertIn('datasets>=3.0,<5', importer)

    def test_tinystories_import_is_raw_byte_level_review_gated_and_diagnostic(self):
        importer = self.code_cells[2]
        self.assertIn("import_tinystories_english.py", importer)
        self.assertIn("APPROVE_TINYSTORIES_AFTER_MANUAL_REVIEW = False", importer)
        self.assertIn('"--approval", "APPROVE"', importer)
        self.assertIn("train_tokens", importer)
        self.assertIn("advanced_initial_checkpoint.pt", importer)
        self.assertIn('capture_output=True, text=True', importer)
        self.assertIn("result.stdout", importer)
        self.assertIn("result.stderr", importer)
        self.assertIn("result.returncode != 0", importer)
        self.assertIn("Existing model, workspace and dataset files were not reset.", importer)

    def test_custom_chat_import_is_optional_and_review_gated(self):
        importer = self.code_cells[3]
        self.assertIn("prepare_qz1_conversation_data.py", importer)
        self.assertIn("PREPARE_OR_VERIFY_CUSTOM_CHAT = False", importer)
        self.assertIn("APPROVE_CUSTOM_CHAT_AFTER_MANUAL_REVIEW = False", importer)
        self.assertIn('"--approval", "APPROVE"', importer)

    def test_stage2_exact_alu_import_and_training_are_separately_gated(self):
        cognitive_import = self.code_cells[5]
        cognitive_train = self.code_cells[6]
        self.assertIn("prepare_qz1_advanced_cognitive_data.py", cognitive_import)
        self.assertIn("PREPARE_OR_VERIFY_COGNITIVE = False", cognitive_import)
        self.assertIn("APPROVE_COGNITIVE_AFTER_MANUAL_REVIEW = False", cognitive_import)
        self.assertIn("RUN_COGNITIVE_TRAINING = False", cognitive_train)
        self.assertIn("PROMOTE_COGNITIVE_AFTER_REVIEW = False", cognitive_train)
        self.assertIn("train_qz1_advanced_cognitive_traces.py", cognitive_train)
        self.assertIn('"--device", "cuda"', cognitive_train)
        self.assertIn('"--train-planner"', cognitive_train)
        self.assertIn('"--planner-loss-weight", "0.1"', cognitive_train)
        self.assertIn('status.get("status") != "completed"', cognitive_train)
        self.assertIn("promote_qz1_advanced_checkpoint.py", cognitive_train)
        self.assertIn('"--stage", "cognitive"', cognitive_train)

    def test_gpu_training_is_disabled_and_reports_byte_exposures(self):
        training = self.code_cells[4]
        self.assertIn("RUN_GPU_TRAINING = False", training)
        self.assertIn("torch.cuda.is_available()", training)
        self.assertIn('"--device", "cuda"', training)
        self.assertIn('pretrain.get("status") != "approved"', training)
        self.assertIn('conversations.get("status") != "approved"', training)
        self.assertIn("planned_exposures", training)
        self.assertIn("pretrain.get(\"token_unit\") != \"utf8_byte\"", training)
        self.assertIn("advanced_parameter_count", training)


if __name__ == "__main__":
    unittest.main()
