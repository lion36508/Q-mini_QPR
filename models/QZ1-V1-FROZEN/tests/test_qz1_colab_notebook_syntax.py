# SPDX-License-Identifier: Apache-2.0
"""Keep the published CPU Colab notebook's Python cells syntax-valid in CI."""

from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "colab" / "QZ1-40M-CPU-Google-Drive.ipynb"


class QZ1ColabNotebookSyntaxTests(unittest.TestCase):
    def test_notebook_json_and_python_cells_are_valid(self):
        payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(payload.get("nbformat"), 4)
        self.assertEqual(payload.get("nbformat_minor"), 5)
        cells = payload.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 2)

        code_cells = 0
        for index, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), {"markdown", "code"})
            source = cell.get("source")
            self.assertIsInstance(source, list)
            self.assertTrue(all(isinstance(line, str) for line in source))
            if cell["cell_type"] == "code":
                code_cells += 1
                compile("".join(source), f"{NOTEBOOK.name}:cell-{index}", "exec")
        self.assertGreaterEqual(code_cells, 1)

    def test_approval_gate_uses_a_valid_python_string(self):
        payload = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "".join(
            "".join(cell.get("source", []))
            for cell in payload["cells"]
            if cell.get("cell_type") == "code"
        )
        self.assertIn('decision = input(\n        "\\nAfter reviewing', source)
        self.assertIn('if decision != "APPROVE":', source)
        self.assertIn('scripts/run_qz1_40m_cpu_stage1.py', source)
        self.assertIn('--approve-oasst1', source)


if __name__ == "__main__":
    unittest.main()
