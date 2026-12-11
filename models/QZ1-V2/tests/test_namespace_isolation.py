from pathlib import Path

import qz1_v2


def test_v2_package_has_its_own_identity():
    assert qz1_v2.MODEL_FAMILY == "QZ1-V2"
    assert qz1_v2.IMPLEMENTATION_STATUS == "isolation-scaffold-only"
    assert qz1_v2.__version__ == "0.1.0.dev0"


def test_v2_source_does_not_import_legacy_packages():
    source_root = Path(__file__).parents[1] / "src" / "qz1_v2"
    forbidden = ("qz1", "qmini", "qz1_training")
    for path in source_root.rglob("*.py"):
        content = path.read_text(encoding="utf-8")
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                assert not any(
                    stripped.startswith(f"import {name}")
                    or stripped.startswith(f"from {name}")
                    or f" {name}." in stripped
                    for name in forbidden
                ), f"legacy runtime import found in {path}: {line}"
