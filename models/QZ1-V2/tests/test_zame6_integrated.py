# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from qz1_v2.memory.zame6 import ZAME6, ZAME6Config, ZAME6State


class IntegratedZAME6Tests(unittest.TestCase):
    def make(self, **kwargs):
        config = ZAME6Config(
            num_heads=2, key_dim=6, value_dim=8, num_banks=5, active_banks=2,
            **kwargs,
        )
        return ZAME6(config)

    def normalized(self, batch=2, time=1, heads=2, dim=6):
        q = torch.nn.functional.normalize(torch.randn(batch, time, heads, dim), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(batch, time, heads, dim), dim=-1)
        v = torch.randn(batch, time, heads, 8).clamp(-2.0, 2.0)
        return q, k, v

    def test_init_state_has_fixed_shape_and_stream_owned_counts(self):
        model = self.make()
        state = model.init_state(3, "cpu")
        self.assertEqual(tuple(state.memory.shape), (3, 2, 5, 8, 6))
        self.assertEqual(tuple(state.write_counts.shape), (3, 2, 5))
        self.assertEqual(int(state.write_counts.sum()), 0)
        moved = state.detach().to("cpu", dtype=torch.float64)
        self.assertEqual(moved.memory.dtype, torch.float64)
        self.assertEqual(moved.write_counts.dtype, torch.long)

    def test_beta_one_exact_overwrite_for_unit_key(self):
        torch.manual_seed(3101)
        model = self.make(enable_dual_clock=False, alpha_default=1.0)
        query = torch.nn.functional.normalize(torch.randn(2, 2, 6), dim=-1)
        key = torch.nn.functional.normalize(torch.randn(2, 2, 6), dim=-1)
        value = torch.randn(2, 2, 8).clamp(-1, 1)
        output, state, aux = model.forward_step(
            key, key, value, beta=1.0, return_aux=True
        )
        self.assertTrue(torch.isfinite(output).all())
        ids = aux["selected_bank_ids"]
        for b in range(2):
            for h in range(2):
                slot = int(ids[b, h, 0])
                torch.testing.assert_close(
                    state.memory[b, h, slot] @ key[b, h],
                    value[b, h],
                    atol=2e-5, rtol=2e-5,
                )
        self.assertEqual(int(state.write_counts.sum()), 8)

    def test_stable_topk_ties_and_route_weights(self):
        model = self.make(enable_dual_clock=False)
        with torch.no_grad():
            model.router.weight.zero_()
            model.router.bias.zero_()
        q, k, v = self.normalized()
        _, _, aux = model.forward_step(q[:, 0], k[:, 0], v[:, 0], return_aux=True)
        self.assertEqual(aux["selected_bank_ids"].tolist(), [[[0, 1], [0, 1]]] * 2)
        torch.testing.assert_close(
            aux["route_weights"].sum(dim=-1),
            torch.ones(2, 2),
        )

    def test_only_selected_banks_change_and_write_counts_match_ids(self):
        model = self.make(enable_dual_clock=False)
        state = model.init_state(2, "cpu")
        state = ZAME6State(
            torch.randn_like(state.memory),
            state.write_counts,
        )
        original = state.memory.clone()
        q, k, v = self.normalized()
        _, next_state, aux = model.forward_step(q[:, 0], k[:, 0], v[:, 0], state, return_aux=True)
        for b in range(2):
            for h in range(2):
                selected = set(aux["selected_bank_ids"][b, h].tolist())
                for bank in range(5):
                    if bank not in selected:
                        self.assertTrue(torch.equal(
                            next_state.memory[b, h, bank],
                            original[b, h, bank],
                        ))
                    else:
                        self.assertEqual(
                            int(next_state.write_counts[b, h, bank]),
                            1,
                        )
        self.assertFalse(torch.equal(state.memory, next_state.memory))

    def test_batch_composition_and_permutation_do_not_change_routing(self):
        torch.manual_seed(3102)
        model = self.make(enable_dual_clock=False)
        q, k, v = self.normalized(batch=3)
        _, _, alone = model.forward_step(q[1, 0:1], k[1, 0:1], v[1, 0:1], return_aux=True)
        _, _, together = model.forward_step(q[:, 0], k[:, 0], v[:, 0], return_aux=True)
        self.assertEqual(alone["selected_bank_ids"][0].tolist(), together["selected_bank_ids"][1].tolist())
        perm = torch.tensor([2, 0, 1])
        _, _, permuted = model.forward_step(q[perm, 0], k[perm, 0], v[perm, 0], return_aux=True)
        inverse = torch.argsort(perm)
        self.assertTrue(torch.equal(
            together["selected_bank_ids"],
            permuted["selected_bank_ids"][inverse],
        ))

    def test_chunked_sequence_matches_stepwise_and_last_only(self):
        torch.manual_seed(3103)
        model = self.make(enable_dual_clock=True)
        q, k, v = self.normalized(batch=2, time=7)
        full, full_state = model.forward_sequence(q, k, v)
        state = None
        outputs = []
        for start, end in ((0, 2), (2, 5), (5, 7)):
            chunk, state = model.forward_sequence(
                q[:, start:end], k[:, start:end], v[:, start:end], state
            )
            outputs.append(chunk)
        torch.testing.assert_close(torch.cat(outputs, dim=1), full, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(state.memory, full_state.memory, atol=2e-6, rtol=2e-6)
        last, _ = model.forward_sequence(q, k, v, return_last_only=True)
        torch.testing.assert_close(last, full[:, -1])

    def test_optional_rotation_and_signed_power_paths_are_finite(self):
        model = self.make(enable_plane_rotation=True, enable_signed_power=True)
        q, k, v = self.normalized()
        output, state = model.forward_step(q[:, 0], k[:, 0], v[:, 0])
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(state.memory).all())

    def test_forward_backward_has_finite_parameter_gradients(self):
        model = self.make(enable_dual_clock=False)
        q, k, v = self.normalized()
        output, _ = model.forward_step(q[:, 0], k[:, 0], v[:, 0])
        loss = output.square().mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(grads)
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))

    def test_reset_mask_clears_old_state_before_current_token_write(self):
        model = self.make(enable_dual_clock=False)
        state = model.init_state(2, "cpu")
        filled = ZAME6State(
            memory=torch.ones_like(state.memory),
            write_counts=torch.ones_like(state.write_counts),
        )
        q = torch.tensor([[[1.0,0,0,0,0,0],[0,1.0,0,0,0,0]]] * 2)
        k = q.clone()
        value = torch.tensor([[[2.0,3.0,0,0,0,0,0,0],[4.0,5.0,0,0,0,0,0,0]]] * 2)
        reset = torch.tensor([True, False])
        _, next_state, aux = model.forward_step(
            q, k, value, filled, beta=1.0, reset_mask=reset, return_aux=True
        )
        chosen = aux["selected_bank_ids"]
        for h in range(2):
            bank = int(chosen[0,h,0])
            torch.testing.assert_close(
                next_state.memory[0,h,bank] @ k[0,h],
                value[0,h],
                atol=2e-5, rtol=2e-5,
            )
            unselected = set(range(5)) - set(chosen[0,h].tolist())
            for slot in unselected:
                self.assertTrue(torch.equal(
                    next_state.memory[0,h,slot],
                    torch.zeros_like(next_state.memory[0,h,slot]),
                ))
        self.assertTrue(torch.all(next_state.write_counts[0].sum(-1) == 2))
        self.assertTrue(torch.all(next_state.write_counts[1].sum(-1) == 7))

    def test_forward_sequence_reset_mask_has_chunk_equivalence(self):
        torch.manual_seed(3120)
        model = self.make(enable_dual_clock=False)
        q,k,v = self.normalized(batch=2,time=6)
        reset = torch.tensor([[False,False,True,False,False,True],
                              [False,True,False,False,False,False]])
        full, full_state = model.forward_sequence(q,k,v,reset_mask=reset)
        state = None
        outputs=[]
        for start,end in ((0,2),(2,4),(4,6)):
            chunk,state = model.forward_sequence(
                q[:,start:end],k[:,start:end],v[:,start:end],state,
                reset_mask=reset[:,start:end],
            )
            outputs.append(chunk)
        torch.testing.assert_close(torch.cat(outputs,dim=1),full,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(state.memory,full_state.memory,atol=2e-6,rtol=2e-6)

    def test_invalid_reset_mask_fails_closed(self):
        model = self.make(enable_dual_clock=False)
        q,k,v = self.normalized(batch=2)
        with self.assertRaisesRegex(TypeError,"boolean"):
            model.forward_step(q[:,0],k[:,0],v[:,0],reset_mask=torch.ones(2))
        with self.assertRaisesRegex(ValueError,"shape"):
            model.forward_step(q[:,0],k[:,0],v[:,0],reset_mask=torch.ones(2,dtype=torch.bool).view(1,2))

    def test_invalid_shapes_values_and_beta_fail_closed(self):
        model = self.make()
        q, k, v = self.normalized()
        with self.assertRaises(ValueError):
            model.forward_step(q[:, 0], k[:, 0], v[:, 0], beta=2.01)
        with self.assertRaises(ValueError):
            model.forward_step(torch.zeros_like(q[:, 0]), k[:, 0], v[:, 0])
        with self.assertRaises(ValueError):
            model.forward_step(q[:, 0], k[:, 0], torch.full_like(v[:, 0], 11.0))
        with self.assertRaises(ValueError):
            model.forward_sequence(q[:, 0], k[:, 0], v[:, 0])


if __name__ == "__main__":
    unittest.main()
