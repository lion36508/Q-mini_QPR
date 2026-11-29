# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.data import (
        ACTION_CALL_ALU,
        ACTION_EMIT,
        ACTION_THINK,
        IGNORE_INDEX,
        QMiniLDLTraceDataset,
    )
    from qz1.scratchpad import ALU_OPCODES


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class TraceDatasetTests(unittest.TestCase):
    def write_jsonl(self, directory, rows):
        path = Path(directory) / "traces.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    def add_instruction(self, row, position, opcode="ADD", src1=0, src2=1, dst=2):
        row["opcodes"] = [IGNORE_INDEX] * len(row["input_ids"])
        row["src1"] = [IGNORE_INDEX] * len(row["input_ids"])
        row["src2"] = [IGNORE_INDEX] * len(row["input_ids"])
        row["dst"] = [IGNORE_INDEX] * len(row["input_ids"])
        row["opcodes"][position] = ALU_OPCODES.index(opcode)
        row["src1"][position] = src1
        row["src2"][position] = src2 if opcode in {
            "ADD", "SUB", "MUL", "DIV", "IDIV", "MOD", "POW",
            "EQ", "LT", "LE", "GT", "GE", "AND", "OR", "XOR"
        } else IGNORE_INDEX
        row["dst"][position] = dst
        return row

    def test_indexed_jsonl_and_collator_mask_padding_and_missing_regression(self):
        first = self.add_instruction({
            "input_ids": [1, 10, 2],
            "actions": [ACTION_THINK, ACTION_CALL_ALU, ACTION_EMIT],
            "uncertainty": [0.4, 0.2, None],
            "residual": [0.5, None, 0.0],
        }, 1)
        second = {
            "input_ids": [1, 5],
            "actions": [ACTION_THINK, ACTION_EMIT],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_jsonl(directory, [first, second])
            dataset = QMiniLDLTraceDataset(
                path, vocab_size=64, register_count=8, pad_token_id=0
            )
            self.assertEqual(len(dataset), 2)
            self.assertEqual(len(dataset.fingerprint), 64)
            batch = dataset.collate_fn([dataset[0], dataset[1]])

        self.assertEqual(tuple(batch["input_ids"].shape), (2, 3))
        self.assertEqual(batch["attention_mask"].tolist(), [
            [True, True, True], [True, True, False]
        ])
        self.assertEqual(batch["input_ids"][1, 2].item(), 0)
        self.assertEqual(batch["labels"][1, 2].item(), IGNORE_INDEX)
        targets = batch["cognitive_targets"]
        self.assertEqual(targets.actions[1, 2].item(), IGNORE_INDEX)
        self.assertEqual(targets.opcodes[0, 1].item(), ALU_OPCODES.index("ADD"))
        self.assertEqual(targets.src2[0, 1].item(), 1)
        self.assertEqual(targets.uncertainty_mask.tolist(), [
            [True, True, False],
            [False, False, False],
        ])
        self.assertEqual(targets.residual_mask.tolist(), [
            [True, False, True],
            [False, False, False],
        ])

    def test_binary_call_alu_requires_second_source_and_unary_rejects_it(self):
        invalid_binary = self.add_instruction({
            "input_ids": [1, 2],
            "actions": [ACTION_THINK, ACTION_CALL_ALU],
        }, 1, opcode="ADD", src2=IGNORE_INDEX)
        invalid_unary = self.add_instruction({
            "input_ids": [1, 2],
            "actions": [ACTION_THINK, ACTION_CALL_ALU],
        }, 1, opcode="SQRT")
        invalid_unary["src2"][1] = 0
        with tempfile.TemporaryDirectory() as directory:
            binary_path = self.write_jsonl(directory, [invalid_binary])
            with self.assertRaises(ValueError):
                QMiniLDLTraceDataset(binary_path, vocab_size=64)
            unary_path = self.write_jsonl(directory, [invalid_unary])
            with self.assertRaises(ValueError):
                QMiniLDLTraceDataset(unary_path, vocab_size=64)

    def test_invalid_tokens_actions_registers_and_alignment_rejected(self):
        examples = [
            {"input_ids": [1, 64], "actions": [0, 2]},
            {"input_ids": [1, 2], "actions": [0]},
            {"input_ids": [1, 2], "actions": [0, 8]},
            self.add_instruction({
                "input_ids": [1, 2],
                "actions": [ACTION_THINK, ACTION_CALL_ALU],
            }, 1, src1=8),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for index, example in enumerate(examples):
                path = self.write_jsonl(directory, [example])
                with self.subTest(index=index), self.assertRaises((ValueError, TypeError)):
                    QMiniLDLTraceDataset(path, vocab_size=64, register_count=8)

    def test_rejects_empty_dataset_and_overlength_without_silent_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory) / "empty.jsonl"
            empty.write_text("\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                QMiniLDLTraceDataset(empty, vocab_size=64)

            row = {"input_ids": [1, 2, 3], "actions": [0, 0, 2]}
            path = self.write_jsonl(directory, [row])
            with self.assertRaises(ValueError):
                QMiniLDLTraceDataset(
                    path, vocab_size=64, max_sequence_length=2
                )


    def test_all_ignored_action_trace_is_rejected(self):
        row = {"input_ids": [1, 2], "actions": [IGNORE_INDEX, IGNORE_INDEX]}
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_jsonl(directory, [row])
            with self.assertRaises(ValueError):
                QMiniLDLTraceDataset(path, vocab_size=64)

    def test_mutating_source_after_indexing_invalidates_dataset(self):
        row = {"input_ids": [1, 2], "actions": [ACTION_THINK, ACTION_EMIT]}
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_jsonl(directory, [row])
            dataset = QMiniLDLTraceDataset(path, vocab_size=64)
            path.write_text(
                json.dumps({"input_ids": [2, 3], "actions": [ACTION_THINK, ACTION_EMIT]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                dataset[0]

    def test_fingerprint_changes_when_source_data_changes(self):
        row = {"input_ids": [1, 2], "actions": [ACTION_THINK, ACTION_EMIT]}
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_jsonl(directory, [row])
            first = QMiniLDLTraceDataset(path, vocab_size=64).fingerprint
            row["actions"] = [ACTION_EMIT, ACTION_EMIT]
            self.write_jsonl(directory, [row])
            second = QMiniLDLTraceDataset(path, vocab_size=64).fingerprint
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
