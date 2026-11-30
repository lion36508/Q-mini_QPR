# SPDX-License-Identifier: Apache-2.0
"""Tests for the external QZ1 GridWorld experience environment."""
from __future__ import annotations

import unittest

from qz1_simulation import GridWorldConfig, QZ1GridWorld


class QZ1GridWorldTests(unittest.TestCase):
    def test_reset_is_reproducible_and_observation_is_textual(self):
        env = QZ1GridWorld(GridWorldConfig(width=5, height=5, max_steps=12))
        first, first_info = env.reset(seed=77)
        second, second_info = env.reset(seed=77)
        self.assertEqual(first, second)
        self.assertEqual(first_info, second_info)
        self.assertIn("goal", first.lower())
        self.assertIn("blocked directions", first.lower())

    def test_wait_returns_environment_feedback(self):
        env = QZ1GridWorld()
        env.reset(seed=4)
        next_observation, reward, terminated, truncated, info = env.step(4)
        self.assertIsInstance(next_observation, str)
        self.assertEqual(reward, -0.02)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["action"], "wait")
        self.assertEqual(info["step"], 1)

    def test_reaching_goal_terminates_with_positive_reward(self):
        env = QZ1GridWorld()
        env.reset(seed=11)
        env.position = env.goal
        _, reward, terminated, truncated, _ = env.step(4)
        self.assertEqual(reward, 1.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        with self.assertRaises(RuntimeError):
            env.step(4)

    def test_step_limit_truncates_and_invalid_actions_fail(self):
        env = QZ1GridWorld(GridWorldConfig(width=4, height=4, max_steps=1))
        env.reset(seed=5)
        with self.assertRaises(ValueError):
            env.step(9)
        _, reward, terminated, truncated, _ = env.step(4)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertLess(reward, 0.0)
        self.assertTrue(env.done)


if __name__ == "__main__":
    unittest.main()
