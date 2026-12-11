from pathlib import Path
import re

import qz1_v2


LEGACY_IMPORT = re.compile(
    r"^(?:from|import)\s+(?:qz1|qmini|qz1_training)(?:[.\s,]|$)"
)


def test_v2_package_has_its_own_identity():
    assert qz1_v2.MODEL_FAMILY == "QZ1-V2"
    assert qz1_v2.IMPLEMENTATION_STATUS == "experimental-correctness-foundation"
    assert qz1_v2.__version__ == "0.2.0.dev0"


def test_v2_source_does_not_import_legacy_packages():
    source_root = Path(__file__).parents[1] / "src" / "qz1_v2"
    for path in source_root.rglob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            assert not LEGACY_IMPORT.match(line.strip()), (
                f"legacy runtime import found in {path}: {line}"
            )
