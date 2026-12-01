# SPDX-License-Identifier: Apache-2.0
"""Syntax and boundary checks for the Phase-1 Colab notebook."""

from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "colab" / "QZ1-Phase1-Standalone-Brain-Experience-Learning.ipynb"


class QZ1Phase1ColabNotebookTests(unittest.TestCase):
    def test_notebook_json_and_python_cells_compile(self):
        payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(payload.get("nbformat"), 4)
        self.assertEqual(payload.get("nbformat_minor"), 5)
        cells = payload.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 6)

        code_cells = 0
        for index, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), {"markdown", "code"})
            source = cell.get("source")
            self.assertIsInstance(source, list)
            self.assertTrue(all(isinstance(line, str) for line in source))
            if cell["cell_type"] == "code":
                code_cells += 1
                compile("".join(source), f"{NOTEBOOK.name}:cell-{index}", "exec")
        self.assertGreaterEqual(code_cells, 4)

    def test_brain_environment_and_language_boundaries_are_explicit(self):
        payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"]
            if cell.get("cell_type") == "code"
        )
        self.assertIn("enable_language_bridge=False", source)
        self.assertIn("compute_sequence_self_supervised_loss", source)
        self.assertIn("train.npz", source)
        self.assertIn("validation.npz", source)
        self.assertNotIn("import gym", source.lower())
        self.assertNotIn("qz1_simulation", source)
        self.assertNotIn("LanguageBridge(", source)
        self.assertIn("No random or placeholder data will be substituted.", source)


if __name__ == "__main__":
    unittest.main()
