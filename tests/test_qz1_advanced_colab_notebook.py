# SPDX-License-Identifier: Apache-2.0
"""Verify the one-click Advanced Drive Upgrade notebook syntax."""
from __future__ import annotations

import json
from pathlib import Path
import unittest


NOTEBOOK = Path(__file__).resolve().parents[1] / "colab" / "QZ1-40M-Advanced-Drive-Upgrade.ipynb"


class QZ1AdvancedColabNotebookTests(unittest.TestCase):
    def test_notebook_json_and_all_python_cells_compile(self):
        payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(payload.get("nbformat"), 4)
        self.assertEqual(payload.get("nbformat_minor"), 5)
        cells = payload.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 2)
        code_count = 0
        for index, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), {"markdown", "code"})
            source = cell.get("source")
            self.assertIsInstance(source, list)
            self.assertTrue(all(isinstance(line, str) for line in source))
            if cell["cell_type"] == "code":
                code_count += 1
                compile("".join(source), f"{NOTEBOOK.name}:cell-{index}", "exec")
        self.assertGreaterEqual(code_count, 1)

    def test_notebook_only_runs_safe_in_place_upgrade_script(self):
        payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("QZ1-40M-Model", source)
        self.assertIn("QZ1-40M-Training", source)
        self.assertIn("upgrade_qz1_40m_advanced_package.py", source)
        self.assertIn("verify_package_integrity", source)
        self.assertIn("verify_workspace_binding", source)
        self.assertNotIn("run_qz1_40m_cpu_stage1.py", source)
        self.assertIn("does NOT claim the new model is trained", source)


if __name__ == "__main__":
    unittest.main()
