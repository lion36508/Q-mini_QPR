# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from qz1_v2.memory.zame6 import ZAME6Config
from qz1_v2.memory.runtime import (
    ZAME6MemoryRuntime,
    ZAME6MemoryRuntimeConfig,
)


class ZAME6MemoryRuntimeTests(unittest.TestCase):
    def make(self, **kwargs):
        config = ZAME6MemoryRuntimeConfig(
            core=ZAME6Config(
                num_heads=2, key_dim=6, value_dim=8, num_banks=5,
                active_banks=2, enable_dual_clock=False,
            ),
            **kwargs,
        )
        return ZAME6MemoryRuntime(config)

    def step_tensors(self, batch=2):
        q = torch.nn.functional.normalize(torch.randn(batch, 2, 6), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(batch, 2, 6), dim=-1)
        v = torch.randn(batch, 2, 8).clamp(-1.0, 1.0)
        return q, k, v

    def test_exact_memory_state_byte_accounting_and_length_independence(self):
        runtime = self.make(enable_microbrain=True)
        state = runtime.init_state(2, "cpu")
        report = state.memory_state_byte_report()
        tensors = {
            "core_memory": state.core.memory,
            "core_write_counts": state.core.write_counts,
            "hopfield_keys": state.hopfield.keys,
            "hopfield_values": state.hopfield.values,
            "hopfield_valid": state.hopfield.valid,
            "hopfield_last_access_step": state.hopfield.last_access_step,
            "ngram_contexts": state.ngram.contexts,
            "ngram_next_tokens": state.ngram.next_tokens,
            "ngram_valid": state.ngram.valid,
            "ngram_last_access_step": state.ngram.last_access_step,
            "ngram_history": state.ngram.history,
            "ngram_history_length": state.ngram.history_length,
            "microbrain_fast_weights": state.microbrain.fast_weights,
        }
        expected = {
            name: tensor.numel() * tensor.element_size()
            for name, tensor in tensors.items()
        }
        self.assertEqual(report["by_tensor_bytes"], expected)
        self.assertEqual(report["total_state_bytes"], sum(expected.values()))
        self.assertEqual(
            report["total_state_bytes"],
            sum(report["by_component_bytes"].values()),
        )
        q,k,v = self.step_tensors(batch=2)
        tokens = torch.tensor([5, 7])
        for _ in range(64):
            _, state, _ = runtime.forward_step(
                q,k,v,state,input_token_ids=tokens
            )
            current = state.memory_state_byte_report()
            self.assertEqual(current["total_state_bytes"], report["total_state_bytes"])
            self.assertEqual(current["by_tensor_bytes"], report["by_tensor_bytes"])

    def test_optional_cache_state_is_owned_and_round_trips(self):
        runtime = self.make()
        state = runtime.init_state(2, "cpu")
        self.assertIsNotNone(state.hopfield)
        self.assertIsNotNone(state.ngram)
        moved = state.detach().to("cpu", dtype=torch.float64)
        self.assertEqual(moved.core.memory.dtype, torch.float64)
        self.assertEqual(moved.hopfield.keys.dtype, torch.float64)
        self.assertEqual(moved.ngram.contexts.dtype, torch.long)

    def test_hopfield_reads_before_current_write_and_then_overwrites(self):
        runtime = self.make(enable_ngram=False)
        q = torch.tensor([[[1.0,0,0,0,0,0],[1.0,0,0,0,0,0]]])
        k = q.clone()
        v1 = torch.tensor([[[1.0,0,0,0,0,0,0,0],[1.0,0,0,0,0,0,0,0]]])
        out1, state, aux1 = runtime.forward_step(q,k,v1,input_token_ids=None)
        self.assertFalse(bool(aux1["hopfield_read"]["retrieval_valid"][0]))
        v2 = torch.tensor([[[2.0,0,0,0,0,0,0,0],[2.0,0,0,0,0,0,0,0]]])
        _, state2, aux2 = runtime.forward_step(q,k,v2,state)
        self.assertTrue(bool(aux2["hopfield_read"]["retrieval_valid"][0]))
        torch.testing.assert_close(
            aux2["hopfield_value"],
            v1,
        )
        self.assertTrue(bool(aux2["hopfield_write"]["overwritten"][0]))

    def test_ngram_cache_suggests_repeated_observed_continuation(self):
        runtime = self.make(enable_hopfield=False, ngram_order=2, vocab_size=64)
        q,k,v = self.step_tensors(batch=1)
        state = None
        aux = None
        for token in (5, 6, 5):
            _, state, aux = runtime.forward_step(
                q,k,v,state,input_token_ids=torch.tensor([token],dtype=torch.long)
            )
        self.assertTrue(bool(aux["ngram_found"][0]))
        self.assertEqual(int(aux["ngram_suggestion"][0]), 6)

    def test_independent_streams_and_cache_disable_path(self):
        runtime = self.make(enable_hopfield=False, enable_ngram=False)
        state = runtime.init_state(2, "cpu")
        self.assertIsNone(state.hopfield)
        self.assertIsNone(state.ngram)
        q,k,v = self.step_tensors()
        out, next_state, aux = runtime.forward_step(q,k,v,state)
        self.assertEqual(next_state.step, 1)
        self.assertEqual(aux, {})
        self.assertEqual(tuple(out.shape),(2,2,8))

    def test_reset_stream_clears_only_selected_row_from_all_memory_layers(self):
        runtime = self.make()
        q,k,v = self.step_tensors(batch=2)
        state = None
        for tokens in (torch.tensor([5, 7]), torch.tensor([6, 8]), torch.tensor([5, 9])):
            _, state, _ = runtime.forward_step(q,k,v,state,input_token_ids=tokens)
        before = state
        reset = runtime.reset_stream(state, torch.tensor([True, False]))
        self.assertEqual(reset.step, before.step)
        self.assertTrue(torch.equal(reset.core.memory[0], torch.zeros_like(reset.core.memory[0])))
        self.assertTrue(torch.equal(reset.core.write_counts[0], torch.zeros_like(reset.core.write_counts[0])))
        self.assertTrue(torch.equal(reset.core.memory[1], before.core.memory[1]))
        self.assertTrue(torch.equal(reset.hopfield.valid[0], torch.zeros_like(reset.hopfield.valid[0])))
        self.assertTrue(torch.equal(reset.hopfield.valid[1], before.hopfield.valid[1]))
        self.assertTrue(torch.equal(reset.ngram.valid[0], torch.zeros_like(reset.ngram.valid[0])))
        self.assertTrue(torch.equal(reset.ngram.valid[1], before.ngram.valid[1]))
        self.assertTrue(torch.equal(reset.ngram.history[0], torch.full_like(reset.ngram.history[0], -1)))
        self.assertTrue(torch.equal(reset.ngram.history[1], before.ngram.history[1]))

    def test_rank16_microbrain_read_is_pure_and_observe_is_explicit(self):
        runtime = self.make(
            enable_hopfield=False,
            enable_ngram=False,
            enable_microbrain=True,
        )
        q,k,v = self.step_tensors(batch=2)
        output, state, aux = runtime.forward_step(q,k,v)
        self.assertIn("microbrain_proposal", aux)
        self.assertEqual(tuple(aux["microbrain_proposal"].shape), tuple(output.shape))
        self.assertTrue(torch.equal(
            state.microbrain.fast_weights,
            torch.zeros_like(state.microbrain.fast_weights),
        ))
        target = torch.ones_like(output)
        proposal, learned, diagnostics = runtime.observe_microbrain(output, target, state)
        self.assertEqual(tuple(proposal.shape), tuple(output.shape))
        self.assertFalse(torch.equal(
            learned.microbrain.fast_weights, state.microbrain.fast_weights
        ))
        reset = runtime.reset_stream(learned, torch.tensor([True, False]))
        self.assertTrue(torch.equal(
            reset.microbrain.fast_weights[0],
            torch.zeros_like(reset.microbrain.fast_weights[0]),
        ))
        self.assertTrue(torch.equal(
            reset.microbrain.fast_weights[1],
            learned.microbrain.fast_weights[1],
        ))

    def test_reset_mask_is_applied_before_current_cache_and_memory_writes(self):
        runtime = self.make(enable_microbrain=True)
        q,k,v = self.step_tensors(batch=2)
        state = None
        for tokens in (torch.tensor([5,7]), torch.tensor([6,8])):
            _, state, _ = runtime.forward_step(q,k,v,state,input_token_ids=tokens)
        reset = torch.tensor([True, False])
        _, next_state, aux = runtime.forward_step(
            q,k,v,state,input_token_ids=torch.tensor([5,9]),reset_mask=reset
        )
        self.assertFalse(bool(aux["hopfield_read"]["retrieval_valid"][0]))
        self.assertEqual(int(next_state.ngram.history_length[0]),1)
        self.assertTrue(torch.equal(
            next_state.core.write_counts[0].sum(-1),
            torch.full_like(next_state.core.write_counts[0].sum(-1),2),
        ))
        self.assertTrue(torch.equal(
            next_state.microbrain.fast_weights[0],
            torch.zeros_like(next_state.microbrain.fast_weights[0]),
        ))
        self.assertFalse(torch.equal(
            next_state.hopfield.valid[0],
            torch.zeros_like(next_state.hopfield.valid[0]),
        ))

    def test_requires_token_ids_only_when_ngram_cache_enabled(self):
        runtime = self.make(enable_ngram=True, enable_hopfield=False)
        q,k,v = self.step_tensors()
        with self.assertRaisesRegex(ValueError,"input_token_ids"):
            runtime.forward_step(q,k,v)
        runtime_no_ngram = self.make(enable_ngram=False, enable_hopfield=True)
        with self.assertRaisesRegex(ValueError,"disabled"):
            runtime_no_ngram.forward_step(q,k,v,input_token_ids=torch.tensor([1,2]))


if __name__ == "__main__":
    unittest.main()
