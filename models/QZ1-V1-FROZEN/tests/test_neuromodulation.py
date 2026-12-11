# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.neuromodulation import TriNeuromodulatoryGainSystem


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class NeuromodulatoryGainTests(unittest.TestCase):
    def test_modulator_ranges_and_contraction_bound(self):
        torch.manual_seed(820)
        module = TriNeuromodulatoryGainSystem(12)
        context = torch.randn(3, 12)
        error = torch.tensor([0.1, 0.4, 0.9])
        prev = torch.tensor([0.8, 0.6, 0.3])
        curr = torch.tensor([0.2, 0.7, 0.4])
        alpha = torch.full((3, 16), 0.99999)
        beta = torch.ones_like(alpha)
        pinned = torch.zeros_like(alpha, dtype=torch.bool)
        pinned[:, :4] = True
        result = module(context, error, prev, curr, alpha, beta, pinned_mask=pinned)
        for signal in (result.acetylcholine, result.norepinephrine):
            self.assertTrue(bool(((signal >= 0) & (signal <= 1)).all()))
        self.assertTrue(bool(((result.dopamine > -1) & (result.dopamine < 1)).all()))
        self.assertTrue(bool((result.alpha_effective < 1).all()))
        self.assertTrue(bool((result.beta_effective < 2).all()))
        self.assertTrue(bool((result.contraction_bound < 1).all()))
        self.assertTrue(torch.equal(result.alpha_effective[:, :4], torch.full((3, 4), 0.99999).clamp(max=1- module.contraction_margin)))

    def test_ne_resets_working_alpha_but_preserves_pinned_path(self):
        module = TriNeuromodulatoryGainSystem(4, rho_fast=0.5, rho_slow=0.99)
        context = torch.randn(2, 4)
        state = module.initial_state(2)
        alpha = torch.full((2, 3), 0.95)
        beta = torch.ones_like(alpha)
        pinned = torch.tensor([[True, False, False], [True, False, False]])
        low = module(context, torch.zeros(2), torch.ones(2), torch.ones(2), alpha, beta, state=state, pinned_mask=pinned)
        high = module(context, torch.tensor([10.0, 10.0]), torch.ones(2), torch.ones(2), alpha, beta, state=state, pinned_mask=pinned)
        self.assertTrue(torch.allclose(low.alpha_effective[:, 0], high.alpha_effective[:, 0]))
        self.assertTrue(bool((high.alpha_effective[:, 1:] < low.alpha_effective[:, 1:]).all()))

    def test_state_updates_and_gradients(self):
        module = TriNeuromodulatoryGainSystem(8)
        context = torch.randn(2, 8, requires_grad=True)
        alpha = torch.full((2, 4), 0.9)
        result = module(context, torch.tensor([0.3, 0.7]), torch.tensor([0.6, 0.4]), torch.tensor([0.2, 0.8]), alpha, torch.ones_like(alpha))
        (result.acetylcholine.mean() + result.beta_effective.mean()).backward()
        self.assertTrue(torch.isfinite(context.grad).all())
        self.assertTrue(torch.isfinite(module.ach_head.weight.grad).all())
        self.assertTrue(torch.isfinite(result.next_state.error_variance).all())

    def test_invalid_beta_alpha_and_nonfinite_inputs_fail_closed(self):
        module = TriNeuromodulatoryGainSystem(4)
        args = (torch.randn(2, 4), torch.zeros(2), torch.zeros(2), torch.zeros(2))
        with self.assertRaises(ValueError):
            module(*args, torch.ones(2, 3) * 1.1, torch.ones(2, 3))
        with self.assertRaises(ValueError):
            module(*args, torch.ones(2, 3), torch.ones(2, 3) * 2.1)
        with self.assertRaises(ValueError):
            module(args[0], torch.tensor([0.0, float("nan")]), args[2], args[3], torch.ones(2, 3), torch.ones(2, 3))


if __name__ == "__main__":
    unittest.main()
