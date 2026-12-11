# SPDX-License-Identifier: Apache-2.0
import unittest

from benchmarks.qz1_tasks import (
    BIND_TOKEN_ID,
    IGNORE_INDEX,
    QUERY_TOKEN_ID,
    compose_s5,
    make_mqar_dataset,
    make_mqar_example,
    make_modular_count_example,
    make_parity_example,
    make_s5_composition_example,
    score_mqar,
)


class MqarGeneratorTests(unittest.TestCase):
    def test_forced_overwrite_is_latest_value_and_causal_target_is_aligned(self):
        example = make_mqar_example(
            n_bindings=12, key_vocab=9, value_vocab=13, seed=22,
            ensure_query_overwrite=True,
        )
        self.assertTrue(example.query_was_overwritten)
        latest = {
            key: value for key, value in example.write_pairs
        }
        self.assertEqual(latest[example.query_key], example.expected_value)
        self.assertEqual(example.training_input_ids[:-1], example.prompt_ids)
        self.assertEqual(example.training_input_ids[-1], example.expected_value_token_id)
        self.assertEqual(example.labels[:-1], (IGNORE_INDEX,) * (len(example.labels) - 1))
        self.assertEqual(example.labels[-1], example.expected_value_token_id)
        self.assertEqual(example.prompt_ids[0], BIND_TOKEN_ID)
        self.assertEqual(example.prompt_ids[-2], QUERY_TOKEN_ID)

    def test_seeded_dataset_is_reproducible_and_has_requested_size(self):
        first = make_mqar_dataset(20, n_bindings=10, seed=91)
        second = make_mqar_dataset(20, n_bindings=10, seed=91)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertTrue(all(item.query_was_overwritten for item in first))

    def test_mqar_metrics_report_total_and_overwrite_slice(self):
        examples = (
            make_mqar_example(n_bindings=4, seed=1),
            make_mqar_example(n_bindings=4, seed=2),
            make_mqar_example(n_bindings=4, seed=3),
        )
        predictions = [item.expected_value_token_id for item in examples]
        predictions[1] += 1
        metrics = score_mqar(examples, predictions)
        self.assertEqual(metrics.total, 3)
        self.assertEqual(metrics.exact_matches, 2)
        self.assertAlmostEqual(metrics.accuracy, 2 / 3)
        self.assertEqual(metrics.overwrite_total, 3)
        self.assertEqual(metrics.overwrite_exact_matches, 2)
        self.assertAlmostEqual(metrics.overwrite_accuracy, 2 / 3)

    def test_invalid_mqar_arguments_and_scores_fail_closed(self):
        with self.assertRaises(ValueError):
            make_mqar_example(n_bindings=1, ensure_query_overwrite=True)
        with self.assertRaises(ValueError):
            make_mqar_example(n_bindings=2, value_vocab=1)
        with self.assertRaises(ValueError):
            make_mqar_example(n_bindings=0)
        with self.assertRaises(ValueError):
            make_mqar_dataset(0)
        with self.assertRaises(ValueError):
            score_mqar((), ())
        examples = (make_mqar_example(),)
        with self.assertRaises(ValueError):
            score_mqar(examples, ())
        with self.assertRaises(TypeError):
            score_mqar(examples, (True,))


class AlgorithmicStateGeneratorTests(unittest.TestCase):
    def test_parity_and_mod3_labels_match_direct_count(self):
        parity = make_parity_example(length=257, seed=7)
        mod3 = make_modular_count_example(length=1024, modulus=3, seed=8)
        self.assertEqual(parity.residue, sum(parity.symbols) % 2)
        self.assertEqual(mod3.residue, sum(mod3.symbols) % 3)
        self.assertEqual(set(parity.symbols), {0, 1})
        self.assertEqual(set(mod3.symbols), {0, 1})

    def test_modular_generator_is_reproducible_and_supports_empty_sequence(self):
        self.assertEqual(
            make_modular_count_example(length=80, modulus=3, seed=17),
            make_modular_count_example(length=80, modulus=3, seed=17),
        )
        empty = make_modular_count_example(length=0, modulus=3, seed=0)
        self.assertEqual(empty.symbols, ())
        self.assertEqual(empty.residue, 0)

    def test_s5_composition_identity_and_generated_target(self):
        identity = (0, 1, 2, 3, 4)
        sample = (1, 0, 2, 3, 4)
        self.assertEqual(compose_s5(identity, sample), sample)
        self.assertEqual(compose_s5(sample, identity), sample)
        example = make_s5_composition_example(length=64, seed=31)
        product = identity
        # S5 IDs use the generator's fixed lexicographic tuple encoding.
        from itertools import permutations
        elements = tuple(permutations(range(5)))
        for element_id in example.element_ids:
            product = compose_s5(product, elements[element_id])
        self.assertEqual(product, example.target_permutation)

    def test_invalid_algorithmic_task_arguments(self):
        with self.assertRaises(ValueError):
            make_modular_count_example(length=3, modulus=1)
        with self.assertRaises(ValueError):
            make_s5_composition_example(length=-1)
        with self.assertRaises(TypeError):
            make_parity_example(length=4, seed=True)


if __name__ == "__main__":
    unittest.main()
