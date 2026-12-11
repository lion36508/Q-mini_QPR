# SPDX-License-Identifier: Apache-2.0
import unittest

from qz1_training.rejection_sampling import bounded_verified_rejection_sample


class QZ1RejectionSamplingTests(unittest.TestCase):
    def test_only_independent_verifier_approved_candidates_are_retained(self):
        values = [
            {"answer": "wrong", "think_steps": 1, "alu_calls": 0, "payload": {"id": 0}},
            {"answer": "42", "think_steps": 4, "alu_calls": 1, "payload": {"id": 1}},
            {"answer": "42", "think_steps": 2, "alu_calls": 0, "payload": {"id": 2}},
            {"answer": "42", "think_steps": 17, "alu_calls": 0, "payload": {"id": 3}},
        ]
        seen_verifier = []
        def generate(prompt, index, max_think, max_alu):
            return values[index]
        def verify(prompt, candidate):
            seen_verifier.append(candidate["answer"])
            return candidate["answer"] == "42"

        report = bounded_verified_rejection_sample(
            "the question", generate=generate, verify=verify, max_candidates=4
        )
        self.assertEqual(report.attempted, 4)
        self.assertEqual(len(report.accepted), 2)
        self.assertEqual(report.rejected, 2)
        self.assertEqual(report.selected.payload["id"], 2)
        self.assertEqual(seen_verifier, ["wrong", "42", "42"])

    def test_sampling_requires_four_to_eight_bounded_candidates(self):
        with self.assertRaisesRegex(ValueError, "4 through 8"):
            bounded_verified_rejection_sample(
                "x", generate=lambda *args: {}, verify=lambda *args: True,
                max_candidates=3,
            )


if __name__ == "__main__":
    unittest.main()
