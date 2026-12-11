# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from qz1_v2.conditional_compute import TopKExpertConfig, TopKExpertFFN


class TopKExpertTests(unittest.TestCase):
    def make(self):
        return TopKExpertFFN(TopKExpertConfig(
            model_dim=12, hidden_dim=20, num_experts=4, top_k=2
        ))

    def test_stable_tie_breaking_and_assignment_counts(self):
        model = self.make()
        with torch.no_grad():
            model.router.weight.zero_()
            model.router.bias.zero_()
        hidden = torch.randn(2, 3, 12)
        output, aux = model(hidden, return_aux=True)
        self.assertEqual(aux["selected_experts"].shape, (2, 3, 2))
        self.assertEqual(aux["selected_experts"].unique().tolist(), [0, 1])
        self.assertEqual(int(aux["routed_assignment_count"]), 12)
        self.assertEqual(int(aux["active_expert_count"]), 2)
        self.assertTrue(torch.isfinite(output).all())

    def test_batch_composition_permutation_does_not_change_routes(self):
        torch.manual_seed(6101)
        model = self.make()
        hidden = torch.randn(4, 7, 12)
        _, together = model(hidden, return_aux=True)
        _, single = model(hidden[2:3], return_aux=True)
        self.assertTrue(torch.equal(
            together["selected_experts"][2],
            single["selected_experts"][0],
        ))
        permutation = torch.tensor([3, 2, 0, 1])
        _, permuted = model(hidden[permutation], return_aux=True)
        inverse = torch.argsort(permutation)
        self.assertTrue(torch.equal(
            together["selected_experts"],
            permuted["selected_experts"][inverse],
        ))

    def test_future_perturbations_do_not_change_earlier_token_routes(self):
        torch.manual_seed(6102)
        model = self.make()
        hidden = torch.randn(2, 9, 12)
        changed = hidden.clone()
        changed[:, 5:] = torch.randn_like(changed[:, 5:]) * 100
        _, a = model(hidden, return_aux=True)
        _, b = model(changed, return_aux=True)
        self.assertTrue(torch.equal(
            a["selected_experts"][:, :5],
            b["selected_experts"][:, :5],
        ))

    def test_forward_backward_and_no_dense_all_expert_output(self):
        model = self.make()
        hidden = torch.randn(2, 4, 12, requires_grad=True)
        output, aux = model(hidden, return_aux=True)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(tuple(output.shape), (2, 4, 12))

    def test_invalid_inputs_and_config(self):
        with self.assertRaises(ValueError):
            TopKExpertConfig(model_dim=8, hidden_dim=8, num_experts=2, top_k=3)
        model = self.make()
        with self.assertRaises(ValueError):
            model(torch.randn(2, 4, 11))
        with self.assertRaises(ValueError):
            model(torch.full((2, 4, 12), float("nan")))


if __name__ == "__main__":
    unittest.main()
