# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from qz1_training.alu_traces import (
    parse_exact_value,
    read_verified_cognitive_jsonl,
    verify_cognitive_trace_record,
)


class QZ1VerifiedALUTraceTests(unittest.TestCase):
    def record(self):
        return {
            "input_ids": [257, 259, 262, 65, 66],
            "language_labels": [-100, -100, -100, 65, 66],
            "initial_registers": [2, 3],
            "actions": [
                {
                    "position": 2, "action": "CALL_ALU", "opcode": "ADD",
                    "src1": 0, "src2": 1, "dst": 2, "expected_result": 5,
                },
                {"position": 4, "action": "EMIT"},
            ],
        }

    def test_verifier_executes_alu_and_builds_token_aligned_targets(self):
        trace = verify_cognitive_trace_record(self.record())
        self.assertEqual(trace.action_targets[2], 1)
        self.assertEqual(trace.action_targets[4], 2)
        self.assertEqual(trace.opcode_targets[2], 2)  # ALU_OPCODES order: SET,COPY,ADD
        self.assertEqual(trace.src1_targets[2], 0)
        self.assertEqual(trace.src2_targets[2], 1)
        self.assertEqual(trace.dst_targets[2], 2)
        self.assertEqual(trace.alu_events[0].result, 5)
        self.assertEqual(len(trace.fingerprint), 64)

    def test_verifier_rejects_wrong_expected_result(self):
        record = self.record()
        record["actions"][0]["expected_result"] = 6
        with self.assertRaisesRegex(ValueError, "result mismatch"):
            verify_cognitive_trace_record(record)

    def test_verifier_rejects_invalid_alignment_and_unsupported_op(self):
        record = self.record()
        record["actions"][1]["position"] = 2
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            verify_cognitive_trace_record(record)
        record = self.record()
        record["actions"][0]["opcode"] = "PYTHON_EVAL"
        with self.assertRaisesRegex(ValueError, "closed opcode set"):
            verify_cognitive_trace_record(record)

    def test_exact_rational_division_is_verified_without_float(self):
        record = {
            "input_ids": [257, 259, 262],
            "initial_registers": [1, 3],
            "actions": [{
                "position": 1, "action": "CALL_ALU", "opcode": "DIV",
                "src1": 0, "src2": 1, "dst": 2,
                "expected_result": {"numerator": 1, "denominator": 3},
            }],
        }
        trace = verify_cognitive_trace_record(record)
        self.assertEqual(trace.alu_events[0].result, parse_exact_value({
            "numerator": 1, "denominator": 3
        }))

    def test_call_alu_must_leave_a_token_for_teacher_forced_feedback(self):
        record = {
            "input_ids": [257, 259, 262],
            "initial_registers": [2, 3],
            "actions": [{
                "position": 2, "action": "CALL_ALU", "opcode": "ADD",
                "src1": 0, "src2": 1, "dst": 2, "expected_result": 5,
            }],
        }
        with self.assertRaisesRegex(ValueError, "followed by at least one token"):
            verify_cognitive_trace_record(record)

    def test_float_exact_values_are_rejected(self):
        with self.assertRaisesRegex(TypeError, "cannot be floats"):
            parse_exact_value(1.25)

    def test_jsonl_reader_rejects_corrupt_trace_with_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.jsonl"
            record = self.record()
            record["actions"][0]["expected_result"] = 99
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "traces.jsonl:1"):
                list(read_verified_cognitive_jsonl(str(path)))


if __name__ == "__main__":
    unittest.main()
