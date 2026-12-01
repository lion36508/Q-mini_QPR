# SPDX-License-Identifier: Apache-2.0
import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "src" / "qz1"
TRAINING_ROOT = ROOT / "src" / "qz1_training"


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            result.add(node.module)
    return result


class QZ1PackageBoundaryTests(unittest.TestCase):
    def test_model_package_never_imports_training_package(self):
        self.assertTrue(MODEL_ROOT.is_dir())
        imports = set()
        for path in MODEL_ROOT.rglob("*.py"):
            imports.update(imported_modules(path))
        self.assertFalse(
            any(name == "qz1_training" or name.startswith("qz1_training.")
                for name in imports),
            "the model/runtime package must not depend on the training package",
        )

    def test_training_package_depends_on_model_package_in_one_direction(self):
        self.assertTrue(TRAINING_ROOT.is_dir())
        imports = set()
        for path in TRAINING_ROOT.rglob("*.py"):
            imports.update(imported_modules(path))
        self.assertIn("qz1.brain_memory_40m", imports)
        self.assertFalse(any(name.startswith("qmini") for name in imports))


if __name__ == "__main__":
    unittest.main()
