# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from qz1_v2.mtp import MultiTokenPredictionHead


class MultiTokenPredictionTests(unittest.TestCase):
    def make(self, horizons=3):
        return MultiTokenPredictionHead(model_dim=12, vocab_size=31, horizons=horizons)

    def test_forward_shape_and_horizon_specific_losses(self):
        torch.manual_seed(6201)
        head = self.make()
        hidden = torch.randn(2, 8, 12, requires_grad=True)
        token_ids = torch.randint(0, 31, (2, 8))
        result = head.loss(hidden, token_ids)
        self.assertEqual(tuple(result.logits.shape), (2, 8, 3, 31))
        self.assertEqual(len(result.per_horizon_loss), 3)
        self.assertEqual([int(x) for x in result.valid_target_counts], [14, 12, 10])
        result.loss.backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())

    def test_padding_and_document_resets_mask_future_targets(self):
        head = self.make(horizons=3)
        hidden = torch.randn(1, 7, 12)
        tokens = torch.tensor([[1,2,3,4,5,6,7]],dtype=torch.long)
        mask = torch.tensor([[True,True,True,True,True,False,False]])
        resets = torch.tensor([[False,False,True,False,False,False,False]])
        result = head.loss(hidden,tokens,attention_mask=mask,reset_mask=resets)
        # Horizon-1 source t=1 cannot target across reset at position 2.
        self.assertEqual(int(result.valid_target_counts[0]), 3)
        # Horizon-2 source t=0 crosses reset at position 2 and is masked.
        self.assertEqual(int(result.valid_target_counts[1]), 1)
        self.assertTrue(all(torch.isfinite(x) for x in result.per_horizon_loss))

    def test_horizon_with_no_valid_targets_returns_finite_zero(self):
        head = self.make(horizons=4)
        hidden = torch.randn(1, 2, 12, requires_grad=True)
        tokens = torch.tensor([[1,2]],dtype=torch.long)
        result = head.loss(hidden,tokens)
        self.assertEqual([int(x) for x in result.valid_target_counts], [1,0,0,0])
        self.assertEqual(float(result.per_horizon_loss[1]), 0.0)
        # Empty horizons do not dilute the only horizon with valid targets.
        torch.testing.assert_close(result.loss, result.per_horizon_loss[0])
        self.assertTrue(result.loss.requires_grad)
        result.loss.backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())

    def test_all_horizons_empty_produce_differentiable_zero(self):
        head = self.make(horizons=4)
        hidden = torch.randn(1, 1, 12, requires_grad=True)
        tokens = torch.tensor([[1]],dtype=torch.long)
        result = head.loss(hidden,tokens)
        self.assertEqual([int(x) for x in result.valid_target_counts], [0,0,0,0])
        self.assertEqual(float(result.loss.detach()), 0.0)
        result.loss.backward()
        self.assertTrue(torch.equal(hidden.grad, torch.zeros_like(hidden.grad)))

    def test_invalid_inputs_fail_closed(self):
        head = self.make()
        hidden = torch.randn(2, 4, 12)
        with self.assertRaises(TypeError):
            head.loss(hidden,torch.ones(2,4))
        with self.assertRaises(TypeError):
            head.loss(hidden,torch.ones(2,4,dtype=torch.long),reset_mask=torch.ones(2,4))


if __name__ == "__main__":
    unittest.main()
