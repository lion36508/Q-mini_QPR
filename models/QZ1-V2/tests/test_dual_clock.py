# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import torch

from qz1_v2.memory.dual_clock import DualClockConfig, DualClockRetention


class DualClockRetentionTests(unittest.TestCase):
    def make(self, **kwargs):
        config = DualClockConfig(**kwargs)
        return DualClockRetention(config)

    def test_anchor_count_and_working_channels_are_allocated_deterministically(self):
        memory = self.make()
        layout, anchors = memory.channel_layout(32)
        self.assertEqual(anchors, 8)
        self.assertEqual(layout[:8], (None,) * 8)
        counts = [sum(pole == index for pole in layout) for index in range(4)]
        self.assertEqual(counts, [6, 6, 6, 6])
        self.assertEqual(memory.channel_layout(64)[1], 16)

    def test_all_poles_are_log_spaced_and_retention_increases_with_tau(self):
        memory = self.make()
        taus = memory.time_constants()
        self.assertTrue(torch.all(taus[1:] > taus[:-1]))
        ratios = taus[1:] / taus[:-1]
        torch.testing.assert_close(ratios, ratios[0].expand_as(ratios), rtol=1e-12, atol=1e-12)
        alphas = torch.exp(-1.0 / taus)
        self.assertTrue(torch.all(alphas[1:] > alphas[:-1]))
        channel_retention = memory.retention_vector(32, dtype=torch.float64)
        self.assertTrue(torch.all(channel_retention[8:] < 1.0))
        self.assertTrue(torch.all(channel_retention[8:] >= 0.0))

    def test_anchor_retention_one_is_permanent_and_default_anchor_is_near_pinned(self):
        pinned = self.make(anchor_retention=1.0)
        values = torch.ones(1, 1, 1, 32, 2, dtype=torch.float64)
        out = pinned.apply(values)
        torch.testing.assert_close(out[..., :8, :], values[..., :8, :])
        near = self.make(anchor_retention=0.9999)
        near_out = near.apply(values)
        self.assertTrue(torch.all(near_out[..., :8, :] < values[..., :8, :]))
        self.assertTrue(torch.all(near_out[..., :8, :] > 0.9998))

    def test_inactive_banks_are_bitwise_unchanged(self):
        memory = self.make()
        state = torch.randn(2, 3, 2, 32, 5, dtype=torch.float32)
        mask = torch.tensor([[True, False, True], [False, True, False]])
        result = memory.apply(state, mask)
        self.assertTrue(torch.equal(result[0, 1], state[0, 1]))
        self.assertTrue(torch.equal(result[1, 0], state[1, 0]))
        self.assertTrue(torch.equal(result[1, 2], state[1, 2]))
        self.assertFalse(torch.equal(result[0, 0], state[0, 0]))

    def test_headwise_active_mask_and_hand_calculated_selected_decay(self):
        memory = self.make(anchor_retention=1.0, tau_min=2.0, tau_max=16.0)
        state = torch.ones(1, 1, 2, 8, 3, dtype=torch.float64)
        mask = torch.tensor([[[True, False]]])
        result = memory.apply(state, mask)
        retention = memory.retention_vector(8, dtype=torch.float64)
        expected_head = state[0, 0, 0] * retention.view(8, 1)
        torch.testing.assert_close(result[0, 0, 0], expected_head)
        self.assertTrue(torch.equal(result[0, 0, 1], state[0, 0, 1]))

    def test_long_run_retention_stays_finite_and_bounded(self):
        memory = self.make()
        state = torch.ones(1, 2, 1, 32, 4, dtype=torch.float32)
        for _ in range(10000):
            state = memory.apply(state)
        self.assertTrue(torch.isfinite(state).all())
        self.assertTrue(torch.all(state >= 0.0))
        self.assertTrue(torch.all(state <= 1.0))

    def test_empirical_curve_and_finite_horizon_powerlaw_fit_report(self):
        memory = self.make()
        steps = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
        curve = memory.empirical_profile(32, steps)
        self.assertEqual(len(curve), len(steps))
        self.assertTrue(all(curve[i + 1] <= curve[i] for i in range(len(curve) - 1)))
        report = memory.fit_powerlaw_profile(32, steps)
        self.assertGreaterEqual(report["gamma"], 0.0)
        self.assertGreaterEqual(report["log_rms_residual"], 0.0)
        self.assertLessEqual(report["r_squared"], 1.0)
        self.assertEqual(report["horizon"], (1, 512))

    def test_rejects_invalid_dimensions_and_configs(self):
        with self.assertRaises(ValueError):
            self.make().channel_layout(4)
        with self.assertRaises(ValueError):
            self.make().channel_layout(2)
        with self.assertRaises(ValueError):
            DualClockConfig(anchor_retention=0.999)
        with self.assertRaises(ValueError):
            DualClockConfig(tau_min=4.0, tau_max=4.0)
        with self.assertRaises(ValueError):
            DualClockConfig(num_decay_poles=1)

    def test_rejects_invalid_state_and_masks_without_mutating_inputs(self):
        memory = self.make()
        state = torch.ones(1, 2, 1, 32, 3)
        original = state.clone()
        with self.assertRaisesRegex(TypeError, "boolean tensor"):
            memory.apply(state, torch.ones(1, 2))
        with self.assertRaisesRegex(ValueError, "active_mask must have shape"):
            memory.apply(state, torch.ones(1, 3, dtype=torch.bool))
        self.assertTrue(torch.equal(state, original))
        with self.assertRaises(TypeError):
            memory.apply(state, torch.ones(1, 2, dtype=torch.long))
        bad = state.clone()
        bad[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            memory.apply(bad)
