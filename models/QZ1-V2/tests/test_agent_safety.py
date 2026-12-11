# SPDX-License-Identifier: Apache-2.0
import unittest
from qz1_v2.agent.safety import (
    HomeostasisMonitor,HomeostasisSignals,InstinctReflex,OneShotThreatMemory,
    ReflexAction,SafetySignals,
)


class AgentSafetyTests(unittest.TestCase):
    def test_reflex_preempts_cortex_for_damage_and_collision(self):
        d=InstinctReflex().evaluate(SafetySignals(damage_level=.9))
        self.assertEqual(d.action,ReflexAction.WITHDRAW_FROM_THREAT)
        self.assertTrue(d.overridden_cortex)
        d=InstinctReflex().evaluate(SafetySignals(sensor_valid=False))
        self.assertEqual(d.action,ReflexAction.EMERGENCY_STOP)

    def test_no_withdrawal_means_safe_stop_not_unvalidated_command(self):
        d=InstinctReflex().evaluate(SafetySignals(collision_imminent=True,withdraw_available=False))
        self.assertEqual(d.action,ReflexAction.EMERGENCY_STOP)

    def test_homeostasis_pauses_when_compute_is_exhausted(self):
        d=HomeostasisMonitor().evaluate(HomeostasisSignals(compute_budget=0.0))
        self.assertTrue(d.pause_cortex)
        self.assertTrue(d.request_help)

    def test_one_shot_write_requires_verified_event_and_can_be_forgotten(self):
        m=OneShotThreatMemory(similarity_threshold=.78)
        with self.assertRaises(PermissionError):
            m.remember([1,0,0],tag="hazard",severity=1,verified=False)
        mid=m.remember([1,0,0],tag="hazard",severity=1,verified=True)
        hit=m.match([.99,.01,0])
        self.assertIsNotNone(hit); self.assertEqual(hit.memory_id,mid)
        self.assertTrue(m.forget(mid)); self.assertIsNone(m.match([1,0,0]))


if __name__=="__main__": unittest.main()
