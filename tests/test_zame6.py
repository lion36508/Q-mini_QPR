# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.memory import (
        BoundedNgramCopyCache,
        HopfieldCache,
        HopfieldCacheState,
        NgramCacheState,
    )


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class HopfieldCacheTests(unittest.TestCase):
    def make_cache(self, **kwargs):
        options = {
            "capacity": 4,
            "key_dim": 3,
            "value_dim": 2,
            "temperature": 0.1,
            "match_threshold": 0.98,
        }
        options.update(kwargs)
        return HopfieldCache(**options)

    def test_integer_queries_and_write_keys_are_rejected(self):
        cache = self.make_cache()
        state = cache.init_state(1, "cpu")
        with self.assertRaisesRegex(TypeError, "query must be floating point"):
            cache.read(torch.tensor([[1, 0, 0]]), state)
        with self.assertRaisesRegex(TypeError, "key must be floating point"):
            cache.write(
                torch.tensor([[1, 0, 0]]),
                torch.tensor([[1.0, 2.0]]),
                state,
                step=0,
            )
        with self.assertRaisesRegex(TypeError, "value must be floating point"):
            cache.write(
                torch.tensor([[1.0, 0.0, 0.0]]),
                torch.tensor([[1, 2]]),
                state,
                step=0,
            )

    def test_malformed_state_fields_raise_type_error_not_attribute_error(self):
        cache = self.make_cache()
        state = cache.init_state(1, "cpu")
        malformed = HopfieldCacheState(
            keys=state.keys,
            values=None,
            valid=state.valid,
            last_access_step=state.last_access_step,
        )
        with self.assertRaisesRegex(TypeError, "state.values must be a tensor"):
            cache.read(torch.tensor([[1.0, 0.0, 0.0]]), malformed)

    def test_empty_read_returns_zero_and_does_not_claim_a_retrieval(self):
        cache = self.make_cache()
        state = cache.init_state(2, "cpu")
        query = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        values, weights, next_state, diagnostics = cache.read(query, state, step=0)
        self.assertEqual(tuple(values.shape), (2, 2))
        self.assertEqual(tuple(weights.shape), (2, 4))
        self.assertTrue(torch.equal(values, torch.zeros_like(values)))
        self.assertTrue(torch.equal(weights, torch.zeros_like(weights)))
        self.assertFalse(bool(diagnostics["retrieval_valid"].any()))
        self.assertTrue(torch.equal(next_state.last_access_step, state.last_access_step))

    def test_sparsemax_retrieval_is_exact_for_an_orthogonal_key_bank(self):
        cache = self.make_cache(capacity=3)
        state = cache.init_state(1, "cpu")
        state, first = cache.write(
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[2.0, 3.0]]),
            state,
            step=0,
        )
        state, second = cache.write(
            torch.tensor([[0.0, 1.0, 0.0]]),
            torch.tensor([[5.0, 7.0]]),
            state,
            step=1,
        )
        self.assertEqual(first["selected_slot"].tolist(), [0])
        self.assertEqual(second["selected_slot"].tolist(), [1])

        values, weights, next_state, diagnostics = cache.read(
            torch.tensor([[1.0, 0.0, 0.0]]), state, step=2
        )
        torch.testing.assert_close(values, torch.tensor([[2.0, 3.0]]))
        self.assertEqual(weights.tolist(), [[1.0, 0.0, 0.0]])
        self.assertEqual(diagnostics["active_count"].tolist(), [1])
        self.assertEqual(next_state.last_access_step.tolist(), [[2, 1, -1]])

    def test_repeated_key_overwrites_existing_slot_instead_of_duplicating(self):
        cache = self.make_cache(capacity=4, match_threshold=0.99)
        state = cache.init_state(1, "cpu")
        state, _ = cache.write(
            torch.tensor([[1.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 2.0]]),
            state,
            step=0,
        )
        next_state, diagnostics = cache.write(
            torch.tensor([[1.0, 0.01, 0.0]]),
            torch.tensor([[9.0, 8.0]]),
            state,
            step=3,
        )
        self.assertTrue(bool(diagnostics["overwritten"][0]))
        self.assertFalse(bool(diagnostics["evicted"][0]))
        self.assertEqual(diagnostics["selected_slot"].tolist(), [0])
        self.assertEqual(int(next_state.valid.sum()), 1)
        torch.testing.assert_close(next_state.values[0, 0], torch.tensor([9.0, 8.0]))
        self.assertEqual(state.values[0, 0].tolist(), [1.0, 2.0])

    def test_lru_read_updates_access_and_full_cache_evicts_oldest_slot(self):
        cache = self.make_cache(capacity=2)
        state = cache.init_state(1, "cpu")
        key_a = torch.tensor([[1.0, 0.0, 0.0]])
        key_b = torch.tensor([[0.0, 1.0, 0.0]])
        key_c = torch.tensor([[0.0, 0.0, 1.0]])
        state, _ = cache.write(key_a, torch.tensor([[1.0, 0.0]]), state, step=0)
        state, _ = cache.write(key_b, torch.tensor([[2.0, 0.0]]), state, step=1)
        _, _, state, _ = cache.read(key_a, state, step=2)
        self.assertEqual(state.last_access_step.tolist(), [[2, 1]])
        next_state, diagnostic = cache.write(
            key_c, torch.tensor([[3.0, 0.0]]), state, step=3
        )
        self.assertTrue(bool(diagnostic["evicted"][0]))
        self.assertEqual(diagnostic["evicted_slot"].tolist(), [1])
        self.assertEqual(next_state.last_access_step.tolist(), [[2, 3]])
        self.assertTrue(torch.equal(next_state.keys[0, 0], key_a[0]))
        self.assertTrue(torch.equal(next_state.keys[0, 1], key_c[0]))

    def test_lru_tie_breaks_by_lowest_slot_index(self):
        cache = self.make_cache(capacity=2)
        state = cache.init_state(1, "cpu")
        state, _ = cache.write(
            torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0]]), state, step=1
        )
        state, _ = cache.write(
            torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([[2.0, 0.0]]), state, step=1
        )
        result, diagnostic = cache.write(
            torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[3.0, 0.0]]), state, step=2
        )
        self.assertTrue(bool(diagnostic["evicted"][0]))
        self.assertEqual(diagnostic["evicted_slot"].tolist(), [0])
        self.assertTrue(torch.equal(result.keys[0, 1], torch.tensor([0.0, 1.0, 0.0])))

    def test_state_memory_is_fixed_for_fixed_capacity_and_dtype(self):
        cache = self.make_cache(capacity=16, key_dim=8, value_dim=6)
        initial = cache.init_state(2, "cpu", dtype=torch.float32)
        before_bytes = cache.state_size_bytes(initial)
        state = initial
        for step in range(100):
            key = torch.nn.functional.normalize(torch.randn(2, 8), dim=-1)
            value = torch.randn(2, 6)
            state, _ = cache.write(key, value, state, step=step)
        after_bytes = cache.state_size_bytes(state)
        self.assertEqual(before_bytes, after_bytes)
        self.assertEqual(tuple(state.keys.shape), (2, 16, 8))
        self.assertEqual(tuple(state.values.shape), (2, 16, 6))

    def test_batch_streams_are_isolated(self):
        cache = self.make_cache(capacity=2)
        state = cache.init_state(2, "cpu")
        keys = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        values = torch.tensor([[11.0, 1.0], [22.0, 2.0]])
        state, _ = cache.write(keys, values, state, step=0)
        retrieved, weights, _, _ = cache.read(keys, state)
        torch.testing.assert_close(retrieved, values)
        self.assertEqual(weights.tolist(), [[1.0, 0.0], [1.0, 0.0]])

    def test_rejects_zero_nonfinite_malformed_and_backwards_inputs(self):
        cache = self.make_cache()
        state = cache.init_state(1, "cpu")
        with self.assertRaisesRegex(ValueError, "zero or near-zero"):
            cache.write(torch.zeros(1, 3), torch.ones(1, 2), state, step=0)
        with self.assertRaises(ValueError):
            cache.write(torch.tensor([[float("nan"), 0.0, 0.0]]), torch.ones(1, 2), state, step=0)
        with self.assertRaises(ValueError):
            cache.read(torch.zeros(1, 3), state)
        state, _ = cache.write(
            torch.tensor([[1.0, 0.0, 0.0]]), torch.ones(1, 2), state, step=5
        )
        with self.assertRaisesRegex(ValueError, "cannot move backwards"):
            cache.write(torch.tensor([[0.0, 1.0, 0.0]]), torch.ones(1, 2), state, step=4)
        bad_state = HopfieldCacheState(
            state.keys,
            state.values,
            torch.ones(1, 3, dtype=torch.bool),
            state.last_access_step,
        )
        with self.assertRaises(ValueError):
            cache.read(torch.tensor([[1.0, 0.0, 0.0]]), bad_state)

    def test_state_device_transfer_preserves_metadata(self):
        cache = self.make_cache()
        state = cache.init_state(1, "cpu")
        state, _ = cache.write(
            torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[4.0, 5.0]]), state, step=2
        )
        half = state.to("cpu", dtype=torch.float16)
        self.assertEqual(half.keys.dtype, torch.float16)
        self.assertEqual(half.last_access_step.dtype, torch.long)
        self.assertTrue(torch.equal(half.valid, state.valid))


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class BoundedNgramCopyCacheTests(unittest.TestCase):
    def make_cache(self, **kwargs):
        options = {"capacity": 16, "order": 3, "vocab_size": 128}
        options.update(kwargs)
        return BoundedNgramCopyCache(**options)

    def test_exact_context_returns_observed_next_token(self):
        cache = self.make_cache()
        state = cache.init_state(1, "cpu")
        state, diagnostics = cache.observe(
            torch.tensor([[11, 22, 33, 44]], dtype=torch.long),
            state,
            start_step=0,
        )
        self.assertEqual(diagnostics["written"].tolist(), [4])
        prediction, found, _, details = cache.read(
            state, context=torch.tensor([[22, 33]], dtype=torch.long), step=4
        )
        self.assertEqual(prediction.tolist(), [44])
        self.assertTrue(bool(found[0]))
        self.assertGreaterEqual(int(details["matched_slot"][0]), 0)

    def test_duplicate_context_is_overwritten_with_latest_continuation(self):
        cache = self.make_cache(capacity=8)
        state = cache.init_state(1, "cpu")
        state, _ = cache.observe(torch.tensor([[1, 2, 3]]), state, start_step=0)
        state = cache.reset_stream(state, clear_cache=False)
        state, diagnostics = cache.observe(
            torch.tensor([[1, 2, 9]]), state, start_step=3
        )
        self.assertEqual(diagnostics["overwritten"].tolist(), [3])
        prediction, found, _, _ = cache.read(
            state, context=torch.tensor([[1, 2]]), step=6
        )
        self.assertEqual(prediction.tolist(), [9])
        self.assertTrue(bool(found[0]))

    def test_full_cache_evicts_oldest_context_and_keeps_recent_entries(self):
        cache = self.make_cache(capacity=2, order=2)
        state = cache.init_state(1, "cpu")
        state, diagnostics = cache.observe(
            torch.tensor([[10, 20, 30]]), state, start_step=0
        )
        self.assertEqual(diagnostics["evicted"].tolist(), [1])
        evicted_prediction, evicted_found, _, _ = cache.read(
            state, context=torch.tensor([[-1]]), step=3
        )
        retained_prediction, retained_found, _, _ = cache.read(
            state, context=torch.tensor([[10]]), step=3
        )
        newest_prediction, newest_found, _, _ = cache.read(
            state, context=torch.tensor([[20]]), step=3
        )
        self.assertEqual(evicted_prediction.tolist(), [-1])
        self.assertFalse(bool(evicted_found[0]))
        self.assertEqual(retained_prediction.tolist(), [20])
        self.assertTrue(bool(retained_found[0]))
        self.assertEqual(newest_prediction.tolist(), [30])
        self.assertTrue(bool(newest_found[0]))

    def test_padding_does_not_advance_ngram_history_or_write_entries(self):
        cache = self.make_cache(order=3)
        state = cache.init_state(2, "cpu")
        tokens = torch.tensor([[10, 20, 0, 0], [1, 2, 3, 4]], dtype=torch.long)
        mask = torch.tensor([
            [True, True, False, False],
            [True, True, True, True],
        ])
        state, diagnostics = cache.observe(
            tokens, state, start_step=0, attention_mask=mask
        )
        self.assertEqual(diagnostics["written"].tolist(), [2, 4])
        self.assertEqual(state.history.tolist(), [[10, 20], [3, 4]])
        self.assertEqual(state.history_length.tolist(), [2, 2])

    def test_batch_streams_are_isolated_for_identical_contexts(self):
        cache = self.make_cache()
        state = cache.init_state(2, "cpu")
        state, _ = cache.observe(
            torch.tensor([[1, 2, 3], [1, 2, 4]], dtype=torch.long),
            state,
            start_step=0,
        )
        prediction, found, _, _ = cache.read(
            state, context=torch.tensor([[1, 2], [1, 2]], dtype=torch.long)
        )
        self.assertEqual(prediction.tolist(), [3, 4])
        self.assertTrue(bool(found.all()))

    def test_document_reset_clears_history_and_cache_by_default(self):
        cache = self.make_cache()
        state = cache.init_state(1, "cpu")
        state, _ = cache.observe(torch.tensor([[1, 2, 3]]), state, start_step=0)
        state = cache.reset_stream(state)
        prediction, found, _, _ = cache.read(
            state, context=torch.tensor([[1, 2]], dtype=torch.long)
        )
        self.assertEqual(prediction.tolist(), [-1])
        self.assertFalse(bool(found[0]))
        self.assertEqual(state.history.tolist(), [[-1, -1]])
        self.assertFalse(bool(state.valid.any()))

    def test_fixed_state_bytes_do_not_depend_on_sequence_length(self):
        cache = self.make_cache(capacity=32, order=5)
        state = cache.init_state(3, "cpu")
        before = cache.state_size_bytes(state)
        for chunk in range(5):
            tokens = torch.randint(0, 128, (3, 40), dtype=torch.long)
            state, _ = cache.observe(tokens, state, start_step=chunk * 40)
        self.assertEqual(cache.state_size_bytes(state), before)
        self.assertEqual(tuple(state.contexts.shape), (3, 32, 4))

    def test_invalid_tokens_contexts_masks_and_backwards_steps_rejected(self):
        cache = self.make_cache(vocab_size=16)
        state = cache.init_state(1, "cpu")
        with self.assertRaises(ValueError):
            cache.observe(torch.tensor([[1, 16]]), state, start_step=0)
        with self.assertRaises(ValueError):
            cache.observe(
                torch.tensor([[1, 2, 3]]), state, start_step=0,
                attention_mask=torch.tensor([[True, False, True]]),
            )
        state, _ = cache.observe(torch.tensor([[1, 2, 3]]), state, start_step=5)
        with self.assertRaisesRegex(ValueError, "cannot move backwards"):
            cache.observe(torch.tensor([[4]]), state, start_step=4)
        with self.assertRaises(ValueError):
            cache.read(state, context=torch.tensor([[1, -1]], dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
