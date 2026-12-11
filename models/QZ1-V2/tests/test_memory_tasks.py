# SPDX-License-Identifier: Apache-2.0
import unittest

from qz1_v2.benchmarks.memory_tasks import (
    DISTRACTOR_MARKER,
    END_MARKER,
    KEY_TOKEN_BASE,
    QUERY_MARKER,
    VALUE_TOKEN_BASE,
    WRITE_MARKER,
    generate_algorithmic_examples,
    generate_dynamic_overwrite,
    generate_mqar,
    mod3_oracle,
    parity_oracle,
)


class MemoryTaskGeneratorTests(unittest.TestCase):
    def test_mqar_is_seed_deterministic_and_records_query_targets(self):
        first = generate_mqar(count=5, seed=77, min_facts=5, max_facts=9,
                              min_queries=2, max_queries=4,
                              max_overwrites=3, max_distractors=6)
        second = generate_mqar(count=5, seed=77, min_facts=5, max_facts=9,
                               min_queries=2, max_queries=4,
                               max_overwrites=3, max_distractors=6)
        self.assertEqual(first, second)
        for sample in first:
            self.assertGreaterEqual(len(sample.query_positions), 2)
            self.assertEqual(len(sample.query_positions), len(sample.target_value_ids))
            for position, key, target in zip(
                sample.query_positions, sample.query_keys, sample.target_value_ids
            ):
                self.assertEqual(sample.tokens[position], QUERY_MARKER)
                self.assertEqual(sample.tokens[position + 1], KEY_TOKEN_BASE + key)
                self.assertEqual(sample.tokens[position + 2], END_MARKER)
                self.assertGreaterEqual(target, VALUE_TOKEN_BASE)
                # Reconstruct the latest-write oracle from the sequence prefix.
                latest = {}
                prefix = sample.tokens[:position]
                index = 0
                while index < len(prefix):
                    if prefix[index] == WRITE_MARKER:
                        latest[prefix[index + 1] - KEY_TOKEN_BASE] = (
                            prefix[index + 2] - VALUE_TOKEN_BASE
                        )
                        index += 4
                    else:
                        index += 1
                self.assertEqual(target - VALUE_TOKEN_BASE, latest[key])

    def test_mqar_protocol_contains_write_query_and_distractor_markers(self):
        samples = generate_mqar(count=30, seed=10, min_facts=3, max_facts=6,
                                max_distractors=6)
        markers = {token for sample in samples for token in sample.tokens}
        self.assertIn(WRITE_MARKER, markers)
        self.assertIn(QUERY_MARKER, markers)
        self.assertIn(DISTRACTOR_MARKER, markers)

    def test_dynamic_overwrite_target_is_latest_write(self):
        samples = generate_dynamic_overwrite(count=20, seed=9,
                                              min_overwrites=4,
                                              max_overwrites=7,
                                              distractors_per_write=3,
                                              unrelated_facts=3)
        for sample in samples:
            metadata = dict(sample.metadata)
            self.assertEqual(len(sample.target_value_ids), 4)
            self.assertEqual(len(sample.query_positions), 4)
            self.assertEqual(sample.tokens[sample.query_positions[0]], QUERY_MARKER)
            self.assertEqual(
                sample.target_value_ids[0],
                VALUE_TOKEN_BASE + metadata["latest_value"],
            )
            self.assertEqual(metadata["unrelated_facts"], 3)
            self.assertGreaterEqual(metadata["writes"], 4)
            # Every hot-key write changes the stored fact, not just reasserts it.
            hot_values = []
            for position in range(sample.query_positions[0]):
                if sample.tokens[position] == WRITE_MARKER and (
                    sample.tokens[position + 1] == KEY_TOKEN_BASE + sample.query_keys[0]
                ):
                    hot_values.append(sample.tokens[position + 2] - VALUE_TOKEN_BASE)
            self.assertEqual(len(hot_values), metadata["writes"])
            self.assertTrue(all(
                previous != current
                for previous, current in zip(hot_values, hot_values[1:])
            ))
            # Independently reconstruct each key's latest WRITE from its prefix.
            for position, key, target in zip(
                sample.query_positions, sample.query_keys, sample.target_value_ids
            ):
                latest = {}
                index = 0
                while index < position:
                    if sample.tokens[index] == WRITE_MARKER:
                        latest[sample.tokens[index + 1] - KEY_TOKEN_BASE] = (
                            sample.tokens[index + 2] - VALUE_TOKEN_BASE
                        )
                        index += 4
                    else:
                        index += 1
                self.assertEqual(target - VALUE_TOKEN_BASE, latest[key])

    def test_parity_and_mod3_reference_oracles(self):
        self.assertEqual(parity_oracle([1, 0, 1, 1]), 1)
        self.assertEqual(parity_oracle([1, 1, 0, 0]), 0)
        self.assertEqual(mod3_oracle([1, 1, 0, 1]), 0)
        self.assertEqual(mod3_oracle([1, 0, 1]), 2)

    def test_algorithmic_generators_are_deterministic_and_separate_tasks(self):
        for task in ("parity", "mod3", "s5"):
            a = generate_algorithmic_examples(task, count=4, min_length=10,
                                               max_length=25, seed=101)
            b = generate_algorithmic_examples(task, count=4, min_length=10,
                                               max_length=25, seed=101)
            self.assertEqual(a, b)
            self.assertTrue(all(example.task == task for example in a))
        self.assertTrue(all(
            example.target in (0, 1, 2) for example in
            generate_algorithmic_examples("mod3", count=100, min_length=1,
                                           max_length=40, seed=202)
        ))
        self.assertTrue(all(
            0 <= example.target < 120 for example in
            generate_algorithmic_examples("s5", count=100, min_length=1,
                                          max_length=40, seed=303)
        ))

    def test_invalid_tasks_and_parameters_fail_closed(self):
        with self.assertRaises(ValueError):
            generate_algorithmic_examples("nope", count=1, min_length=1,
                                           max_length=3, seed=0)
        with self.assertRaises(ValueError):
            generate_mqar(count=2, seed=1, min_facts=8, max_facts=4)
        with self.assertRaisesRegex(ValueError, "min_queries cannot exceed min_facts"):
            generate_mqar(count=1, seed=2, min_facts=2, max_facts=5,
                          min_queries=3, max_queries=4)
        with self.assertRaises(ValueError):
            generate_dynamic_overwrite(count=1, seed=3, key_vocab=2,
                                       unrelated_facts=2)
        with self.assertRaises(ValueError):
            generate_dynamic_overwrite(count=1, seed=2, min_overwrites=1)
        with self.assertRaisesRegex(ValueError, "value_vocab must be at least 2"):
            generate_dynamic_overwrite(count=1, seed=4, value_vocab=1)
        with self.assertRaises(ValueError):
            parity_oracle([0, 2])


if __name__ == "__main__":
    unittest.main()
