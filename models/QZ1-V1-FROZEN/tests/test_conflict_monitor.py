# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.conflict_monitor import (
        ACCConflictMonitor,
        SecondOrderUserBeliefTracker,
        allow_early_halt,
    )


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class ACCConflictTests(unittest.TestCase):
    def test_conflict_low_for_aligned_confident_state_and_high_for_conflict(self):
        monitor = ACCConflictMonitor()
        first = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        aligned = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        logits = torch.tensor([[10.0, -4.0, -5.0], [0.1, 0.0, -2.0]])
        result = monitor(first, aligned, logits)
        self.assertLess(float(result.energy[0]), 0.1)
        self.assertGreater(float(result.energy[1]), 1.9)
        self.assertTrue(bool(((result.energy >= 0) & (result.energy <= 3)).all()))

    def test_all_guard_metrics_must_clear_for_early_halt(self):
        base = dict(
            uncertainty=torch.tensor([0.02, 0.02]),
            residual=torch.tensor([0.01, 0.01]),
            epistemic_budget=0.1,
            chaos=torch.tensor([-0.2, 0.0]),
            chaos_threshold=0.1,
            acc_energy=torch.tensor([0.1, 0.9]),
            acc_threshold=0.3,
        )
        allow = allow_early_halt(**base)
        self.assertTrue(bool(allow[0]))
        self.assertFalse(bool(allow[1]))
        base["contradiction_energy"] = torch.tensor([0.0, 0.0])
        base["contradiction_threshold"] = 0.1
        self.assertTrue(bool(allow_early_halt(**base)[0]))


    def test_epistemic_budget_combines_uncertainty_and_residual(self):
        allow = allow_early_halt(
            uncertainty=torch.tensor([0.05, 0.09]),
            residual=torch.tensor([0.04, 0.02]),
            epistemic_budget=0.1,
            residual_weight=1.0,
            chaos=torch.tensor([-0.3, 0.0]),
            chaos_threshold=0.1,
            acc_energy=torch.tensor([0.0, 0.0]),
            acc_threshold=0.2,
        )
        self.assertTrue(bool(allow[0]))
        self.assertFalse(bool(allow[1]))

    def test_user_belief_only_updates_on_external_input(self):
        tracker = SecondOrderUserBeliefTracker(16, alpha=0.8)
        previous = tracker.initial_state(2)
        user = torch.randn(2, 16)
        model = torch.randn(2, 16)
        silent = tracker.update(previous, user, torch.tensor([False, False]), model)
        self.assertTrue(torch.equal(silent.belief_state, previous))
        external = tracker.update(previous, user, torch.tensor([True, False]), model)
        self.assertFalse(torch.equal(external.belief_state[0], previous[0]))
        self.assertTrue(torch.equal(external.belief_state[1], previous[1]))
        self.assertEqual(tuple(external.coda_context.shape), (2, 16))

    def test_invalid_action_count_and_masks(self):
        monitor = ACCConflictMonitor()
        with self.assertRaises(ValueError):
            monitor(torch.ones(1, 4), torch.ones(1, 4), torch.ones(1, 1))
        tracker = SecondOrderUserBeliefTracker(8)
        with self.assertRaises(ValueError):
            tracker.update(torch.zeros(1, 2), torch.zeros(1, 8), torch.ones(1), torch.zeros(1, 8))


if __name__ == "__main__":
    unittest.main()
