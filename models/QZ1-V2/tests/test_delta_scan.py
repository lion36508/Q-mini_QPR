# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1_v2.delta_scan import build_delta_affine_transitions, delta_affine_scan


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class DeltaAffineScanTests(unittest.TestCase):
    def _reference(self, keys, values, alphas, betas, initial, eos=None):
        state = initial
        states = []
        for t in range(keys.shape[1]):
            if eos is not None:
                reset = eos[:, t].view(-1, 1, 1)
                state = torch.where(reset, torch.zeros_like(state), state)
            key = keys[:, t]
            projected = torch.einsum("bvk,bk->bv", state, key)
            state = (
                alphas[:, t, None, None]
                * (
                    state
                    - betas[:, t, None, None]
                    * projected.unsqueeze(-1)
                    * key[:, None, :]
                )
                + betas[:, t, None, None]
                * values[:, t, :, None]
                * key[:, None, :]
            )
            states.append(state)
        if states:
            output = torch.stack(states, dim=1)
        else:
            output = values.new_empty(
                values.shape[0], 0, values.shape[2], keys.shape[2]
            )
        return output, state

    def test_random_full_delta_parity_at_every_prefix(self):
        torch.manual_seed(811)
        batch, time, value_dim, key_dim = 3, 11, 4, 5
        keys = torch.nn.functional.normalize(
            torch.randn(batch, time, key_dim, dtype=torch.float64), dim=-1
        )
        values = torch.randn(batch, time, value_dim, dtype=torch.float64)
        alphas = torch.rand(batch, time, dtype=torch.float64)
        betas = torch.rand(batch, time, dtype=torch.float64) * 2.0
        initial = torch.randn(batch, value_dim, key_dim, dtype=torch.float64)
        expected, expected_final = self._reference(
            keys, values, alphas, betas, initial
        )
        actual, actual_final = delta_affine_scan(
            keys, values, alphas, betas, initial
        )
        sequential, sequential_final = delta_affine_scan(
            keys, values, alphas, betas, initial, parallel=False
        )
        torch.testing.assert_close(actual, expected, atol=3e-11, rtol=3e-11)
        torch.testing.assert_close(actual_final, expected_final, atol=3e-11, rtol=3e-11)
        torch.testing.assert_close(sequential, expected, atol=3e-11, rtol=3e-11)
        torch.testing.assert_close(sequential_final, expected_final, atol=3e-11, rtol=3e-11)

    def test_build_affine_transition_shapes_and_eos_mask(self):
        keys = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)
        values = torch.tensor([[[2.0, -3.0], [4.0, 5.0]]], dtype=torch.float64)
        alphas = torch.tensor([[0.5, 0.75]], dtype=torch.float64)
        betas = torch.tensor([[2.0, 1.0]], dtype=torch.float64)
        eos = torch.tensor([[False, True]], dtype=torch.bool)
        matrices, biases = build_delta_affine_transitions(
            keys, values, alphas, betas, eos_mask=eos
        )
        self.assertEqual(tuple(matrices.shape), (1, 2, 2, 2, 2))
        self.assertEqual(tuple(biases.shape), (1, 2, 2, 2))
        expected_first = alphas[0, 0] * (
            torch.eye(2, dtype=torch.float64)
            - betas[0, 0] * torch.outer(keys[0, 0], keys[0, 0])
        )
        torch.testing.assert_close(matrices[0, 0, 0], expected_first)
        self.assertTrue(torch.equal(matrices[:, :, 1], torch.zeros_like(matrices[:, :, 1])))
        expected_current_write = (
            betas[0, 1] * values[0, 1, :, None] * keys[0, 1, None, :]
        )
        torch.testing.assert_close(biases[0, :, 1], expected_current_write)

    def test_exact_gate_boundaries_alpha_zero_beta_two(self):
        keys = torch.nn.functional.normalize(
            torch.tensor([[[1.0, 2.0], [2.0, -1.0], [1.0, 1.0]]],
                         dtype=torch.float64), dim=-1
        )
        values = torch.tensor([[[3.0, -2.0], [1.0, 4.0], [5.0, 2.0]]],
                              dtype=torch.float64)
        alphas = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
        betas = torch.tensor([[2.0, 0.0, 2.0]], dtype=torch.float64)
        initial = torch.full((1, 2, 2), 7.0, dtype=torch.float64)
        expected, expected_final = self._reference(keys, values, alphas, betas, initial)
        actual, final = delta_affine_scan(keys, values, alphas, betas, initial)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(final, expected_final, atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.isfinite(actual).all())

    def test_eos_resets_prior_state_but_keeps_current_write(self):
        torch.manual_seed(812)
        batch, time, value_dim, key_dim = 2, 5, 3, 4
        keys = torch.nn.functional.normalize(
            torch.randn(batch, time, key_dim, dtype=torch.float64), dim=-1
        )
        values = torch.randn(batch, time, value_dim, dtype=torch.float64)
        alphas = torch.full((batch, time), 0.8, dtype=torch.float64)
        betas = torch.full((batch, time), 1.0, dtype=torch.float64)
        initial = torch.randn(batch, value_dim, key_dim, dtype=torch.float64)
        eos = torch.tensor([[True, False, True, True, False],
                            [False, True, False, False, True]], dtype=torch.bool)
        expected, expected_final = self._reference(
            keys, values, alphas, betas, initial, eos
        )
        actual, final = delta_affine_scan(
            keys, values, alphas, betas, initial, eos_mask=eos
        )
        torch.testing.assert_close(actual, expected, atol=3e-11, rtol=3e-11)
        torch.testing.assert_close(final, expected_final, atol=3e-11, rtol=3e-11)
        for b in range(batch):
            for t in range(time):
                if eos[b, t]:
                    expected_write = (
                        betas[b, t] * values[b, t, :, None] * keys[b, t, None, :]
                    )
                    torch.testing.assert_close(actual[b, t], expected_write)
        self.assertTrue(torch.isfinite(actual).all())

    def test_arbitrary_chunk_continuation_and_eos_at_chunk_edges(self):
        torch.manual_seed(813)
        batch, time, value_dim, key_dim = 2, 9, 2, 3
        keys = torch.nn.functional.normalize(
            torch.randn(batch, time, key_dim, dtype=torch.float64), dim=-1
        )
        values = torch.randn(batch, time, value_dim, dtype=torch.float64)
        alphas = torch.rand(batch, time, dtype=torch.float64)
        betas = torch.rand(batch, time, dtype=torch.float64) * 2.0
        initial = torch.randn(batch, value_dim, key_dim, dtype=torch.float64)
        eos = torch.zeros(batch, time, dtype=torch.bool)
        eos[0, 0] = True
        eos[0, 3] = True
        eos[1, 4] = True
        eos[1, 8] = True
        full, full_final = delta_affine_scan(
            keys, values, alphas, betas, initial, eos_mask=eos
        )
        chunks = []
        state = initial
        for start, end in ((0, 3), (3, 5), (5, 9)):
            chunk, state = delta_affine_scan(
                keys[:, start:end], values[:, start:end],
                alphas[:, start:end], betas[:, start:end], state,
                eos_mask=eos[:, start:end],
            )
            chunks.append(chunk)
        torch.testing.assert_close(torch.cat(chunks, dim=1), full,
                                   atol=5e-11, rtol=5e-11)
        torch.testing.assert_close(state, full_final, atol=5e-11, rtol=5e-11)

    def test_empty_sequence_preserves_initial_state(self):
        keys = torch.empty(2, 0, 3, dtype=torch.float64)
        values = torch.empty(2, 0, 4, dtype=torch.float64)
        alphas = torch.empty(2, 0, dtype=torch.float64)
        betas = torch.empty(2, 0, dtype=torch.float64)
        initial = torch.randn(2, 4, 3, dtype=torch.float64)
        states, final = delta_affine_scan(keys, values, alphas, betas, initial)
        self.assertEqual(tuple(states.shape), (2, 0, 4, 3))
        torch.testing.assert_close(final, initial)

    def test_forward_and_gradient_parity(self):
        torch.manual_seed(814)
        batch, time, value_dim, key_dim = 2, 4, 2, 3
        base_raw_keys = torch.randn(batch, time, key_dim, dtype=torch.float64)
        base_values = torch.randn(batch, time, value_dim, dtype=torch.float64)
        base_alphas = torch.rand(batch, time, dtype=torch.float64) * 0.8 + 0.1
        base_betas = torch.rand(batch, time, dtype=torch.float64) * 1.8 + 0.1
        initial = torch.randn(batch, value_dim, key_dim, dtype=torch.float64)

        def make_inputs():
            raw = base_raw_keys.clone().requires_grad_()
            vals = base_values.clone().requires_grad_()
            aa = base_alphas.clone().requires_grad_()
            bb = base_betas.clone().requires_grad_()
            kk = torch.nn.functional.normalize(raw, dim=-1)
            return raw, vals, aa, bb, kk

        raw_seq, val_seq, a_seq, b_seq, k_seq = make_inputs()
        raw_par, val_par, a_par, b_par, k_par = make_inputs()
        out_seq, final_seq = delta_affine_scan(
            k_seq, val_seq, a_seq, b_seq, initial, parallel=False
        )
        out_par, final_par = delta_affine_scan(
            k_par, val_par, a_par, b_par, initial, parallel=True
        )
        loss_seq = out_seq.square().sum() + final_seq.square().sum()
        loss_par = out_par.square().sum() + final_par.square().sum()
        grads_seq = torch.autograd.grad(loss_seq, (raw_seq, val_seq, a_seq, b_seq))
        grads_par = torch.autograd.grad(loss_par, (raw_par, val_par, a_par, b_par))
        torch.testing.assert_close(loss_par, loss_seq, atol=1e-10, rtol=1e-10)
        for left, right in zip(grads_seq, grads_par):
            torch.testing.assert_close(left, right, atol=2e-9, rtol=2e-9)


    def test_every_eos_position_and_chunk_size_matches_reference(self):
        torch.manual_seed(815)
        batch, time, value_dim, key_dim = 2, 7, 3, 4
        keys = torch.nn.functional.normalize(
            torch.randn(batch, time, key_dim, dtype=torch.float64), dim=-1
        )
        values = torch.randn(batch, time, value_dim, dtype=torch.float64)
        alphas = torch.rand(batch, time, dtype=torch.float64)
        betas = torch.rand(batch, time, dtype=torch.float64) * 2.0
        # Exercise exact boundaries and a very small but valid retention.
        alphas[0, 0] = 0.0
        alphas[0, 1] = 1.0
        alphas[1, 0] = 1e-12
        betas[0, 0] = 2.0
        betas[1, 1] = 0.0
        betas[1, 2] = 2.0
        initial = torch.randn(batch, value_dim, key_dim, dtype=torch.float64)

        for eos_position in range(time):
            eos = torch.zeros(batch, time, dtype=torch.bool)
            eos[0, eos_position] = True
            eos[1, (eos_position + 1) % time] = True
            expected, expected_final = self._reference(
                keys, values, alphas, betas, initial, eos
            )
            for chunk_size in (1, 2, 3, 7, 32):
                with self.subTest(eos_position=eos_position, chunk_size=chunk_size):
                    state = initial.clone()
                    outputs = []
                    for start in range(0, time, chunk_size):
                        end = min(time, start + chunk_size)
                        chunk, state = delta_affine_scan(
                            keys[:, start:end],
                            values[:, start:end],
                            alphas[:, start:end],
                            betas[:, start:end],
                            state,
                            eos_mask=eos[:, start:end],
                        )
                        outputs.append(chunk)
                    actual = torch.cat(outputs, dim=1)
                    torch.testing.assert_close(
                        actual, expected, atol=5e-11, rtol=5e-11
                    )
                    torch.testing.assert_close(
                        state, expected_final, atol=5e-11, rtol=5e-11
                    )

    def test_consecutive_eos_resets_old_state_but_writes_each_current_token(self):
        torch.manual_seed(816)
        batch, time, value_dim, key_dim = 1, 6, 2, 3
        keys = torch.nn.functional.normalize(
            torch.randn(batch, time, key_dim, dtype=torch.float64), dim=-1
        )
        values = torch.randn(batch, time, value_dim, dtype=torch.float64)
        alphas = torch.ones(batch, time, dtype=torch.float64)
        betas = torch.ones(batch, time, dtype=torch.float64)
        initial = torch.randn(batch, value_dim, key_dim, dtype=torch.float64)
        eos = torch.tensor([[False, True, True, False, True, True]], dtype=torch.bool)
        expected, expected_final = self._reference(
            keys, values, alphas, betas, initial, eos
        )
        actual, final = delta_affine_scan(
            keys, values, alphas, betas, initial, eos_mask=eos
        )
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(final, expected_final, atol=1e-12, rtol=1e-12)
        for t in (1, 2, 4, 5):
            expected_write = (
                values[0, t, :, None] * keys[0, t, None, :]
            )
            torch.testing.assert_close(actual[0, t], expected_write)

    def test_invalid_gate_key_and_eos_contracts_rejected(self):
        keys = torch.tensor([[[1.0, 0.0]]], dtype=torch.float64)
        values = torch.ones(1, 1, 2, dtype=torch.float64)
        alphas = torch.tensor([[1.01]], dtype=torch.float64)
        betas = torch.tensor([[1.0]], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "alphas must be"):
            delta_affine_scan(keys, values, alphas, betas)
        with self.assertRaisesRegex(ValueError, "betas must be"):
            delta_affine_scan(keys, values, torch.ones_like(alphas),
                              torch.tensor([[2.01]], dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "unit L2 norm"):
            delta_affine_scan(keys * 2.0, values, torch.ones_like(alphas),
                              betas)
        with self.assertRaisesRegex(TypeError, "bool dtype"):
            delta_affine_scan(keys, values, torch.ones_like(alphas), betas,
                              eos_mask=torch.ones(1, 1))
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            delta_affine_scan(keys, values, torch.ones_like(alphas), betas,
                              unit_norm_tolerance=float("inf"))
