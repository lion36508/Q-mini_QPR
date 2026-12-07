# SPDX-License-Identifier: Apache-2.0
"""Pure-Python tests for exact-verified QZ1 Stage-2 cognitive dataset staging."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
try:
    import prepare_qz1_advanced_cognitive_data as importer
    from qz1_training.cognitive_audit import resolve_trace_dataset
finally:
    sys.path.pop(0)
    sys.path.pop(0)


class QZ1AdvancedCognitiveImportTests(unittest.TestCase):
    @staticmethod
    def trace(left: int, right: int, *, opcode: str = "ADD", result: int | None = None, marker: int = 65):
        if result is None:
            if opcode == "ADD":
                result = left + right
            elif opcode == "SUB":
                result = left - right
            elif opcode == "MUL":
                result = left * right
            else:
                raise ValueError(opcode)
        ids = [257, 259, 266, 262, 267, 259, 263, 268, marker]
        return {
            "input_ids": ids,
            "initial_registers": [left, right],
            "actions": [
                {"position": 2, "action": "THINK"},
                {
                    "position": 4,
                    "action": "CALL_ALU",
                    "opcode": opcode,
                    "src1": 0,
                    "src2": 1,
                    "dst": 2,
                    "expected_result": result,
                },
                {"position": 7, "action": "EMIT"},
            ],
        }

    def write_jsonl(self, path: Path, records: list[dict]) -> None:
        path.write_text(
            "".join(json.dumps(item, sort_keys=True) + "\n" for item in records),
            encoding="utf-8",
        )

    def _argv(self, train: Path, validation: Path, workspace: Path) -> list[str]:
        return [
            "prepare",
            "--train-jsonl", str(train),
            "--validation-jsonl", str(validation),
            "--training-dir", str(workspace),
            "--source", "Reviewed QZ1 cognitive trace corpus",
            "--license", "CC0-1.0",
            "--revision", "immutable-trace-revision",
        ]

    def test_verified_cognitive_data_can_be_approved_without_rewriting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "training"
            (workspace / "data").mkdir(parents=True)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            self.write_jsonl(train, [
                self.trace(3, 4, opcode="ADD"),
                self.trace(10, 4, opcode="SUB", marker=66),
            ])
            self.write_jsonl(validation, [
                self.trace(5, 6, opcode="MUL", marker=67),
            ])
            argv = self._argv(train, validation, workspace)
            with patch.object(sys, "argv", argv):
                self.assertEqual(importer.main(), 0)

            data = workspace / "data"
            manifest_path = data / "cognitive_dataset_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "pending_review")
            self.assertEqual(manifest["revision"], "immutable-trace-revision")
            self.assertEqual(manifest["datasets"][0]["verified_alu_calls"], 2)
            staged_train = data / importer.TRAIN_NAME
            staged_validation = data / importer.VALIDATION_NAME
            before = staged_train.read_bytes(), staged_validation.read_bytes()
            with self.assertRaisesRegex(ValueError, "must be approved"):
                resolve_trace_dataset(
                    workspace,
                    importer.TRAIN_NAME,
                    expected_split="cognitive_train",
                )

            with patch.object(sys, "argv", [*argv, "--approval", "APPROVE"]):
                self.assertEqual(importer.main(), 0)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "approved")
            self.assertEqual(
                (staged_train.read_bytes(), staged_validation.read_bytes()),
                before,
            )
            found, digest = resolve_trace_dataset(
                workspace,
                importer.TRAIN_NAME,
                expected_split="cognitive_train",
            )
            self.assertEqual(found, staged_train)
            self.assertEqual(len(digest), 64)

    def test_wrong_expected_result_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "training"
            (workspace / "data").mkdir(parents=True)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            self.write_jsonl(train, [
                self.trace(3, 4, result=999),
                self.trace(10, 4, opcode="SUB", marker=66),
            ])
            self.write_jsonl(validation, [self.trace(5, 6, opcode="MUL", marker=67)])
            argv = self._argv(train, validation, workspace)
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "ALU trace result mismatch"):
                    importer.main()
            data = workspace / "data"
            self.assertFalse((data / importer.TRAIN_NAME).exists())
            self.assertFalse((data / importer.MANIFEST_NAME).exists())

    def test_call_alu_must_have_a_following_token(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "training"
            (workspace / "data").mkdir(parents=True)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            terminal_call = {
                "input_ids": [257, 259, 266, 262, 267],
                "initial_registers": [3, 4],
                "actions": [
                    {"position": 2, "action": "THINK"},
                    {
                        "position": 4,
                        "action": "CALL_ALU",
                        "opcode": "ADD",
                        "src1": 0,
                        "src2": 1,
                        "dst": 2,
                        "expected_result": 7,
                    },
                ],
            }
            self.write_jsonl(train, [
                terminal_call,
                self.trace(10, 4, opcode="SUB", marker=66),
            ])
            self.write_jsonl(validation, [self.trace(5, 6, opcode="MUL", marker=67)])
            argv = self._argv(train, validation, workspace)
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "CALL_ALU must be followed by at least one token"):
                    importer.main()
            data = workspace / "data"
            self.assertFalse((data / importer.TRAIN_NAME).exists())
            self.assertFalse((data / importer.MANIFEST_NAME).exists())

    def test_train_validation_trace_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "training"
            (workspace / "data").mkdir(parents=True)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            shared = self.trace(3, 4)
            self.write_jsonl(train, [shared, self.trace(10, 4, opcode="SUB", marker=66)])
            self.write_jsonl(validation, [shared])
            argv = self._argv(train, validation, workspace)
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    importer.main()
            self.assertFalse((workspace / "data" / importer.MANIFEST_NAME).exists())


if __name__ == "__main__":
    unittest.main()
