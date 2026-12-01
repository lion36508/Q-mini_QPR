# SPDX-License-Identifier: Apache-2.0
"""Syntax and one-cell contract tests for the QZ1 Phase-1 Colab program."""

from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "colab" / "QZ1-Phase1-Standalone-Brain-Experience-Learning.ipynb"
PROGRAM = ROOT / "scripts" / "run_qz1_phase1_brain_colab.py"


class QZ1Phase1ColabNotebookTests(unittest.TestCase):
    def test_notebook_has_one_python_run_cell_and_compiles(self):
        payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(payload.get("nbformat"), 4)
        cells = payload.get("cells")
        self.assertIsInstance(cells, list)
        code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 1)
        source = "".join(code_cells[0]["source"])
        compile(source, NOTEBOOK.name, "exec")

    def test_standalone_program_compiles_and_matches_notebook(self):
        source = PROGRAM.read_text(encoding="utf-8")
        compile(source, PROGRAM.name, "exec")
        payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        notebook_source = "".join(
            "".join(cell["source"])
            for cell in payload["cells"]
            if cell.get("cell_type") == "code"
        )
        self.assertEqual(source, notebook_source)

    def test_import_path_fix_and_phase1_boundaries(self):
        source = PROGRAM.read_text(encoding="utf-8")
        self.assertIn('sys.path.insert(0, str(SRC_DIR))', source)
        self.assertIn('QMINI_INIT = SRC_DIR / "qmini" / "__init__.py"', source)
        self.assertIn("from qmini.core.interface import BrainConfig, SensoryPacket", source)
        self.assertIn("enable_language_bridge=False", source)
        self.assertIn("compute_sequence_self_supervised_loss", source)
        self.assertIn("train.npz", source)
        self.assertIn("validation.npz", source)
        self.assertIn("No random or placeholder data will be substituted.", source)
        self.assertNotIn("import gym", source.lower())
        self.assertNotIn("qz1_simulation", source)
        self.assertNotIn("LanguageBridge(", source)


if __name__ == "__main__":
    unittest.main()
