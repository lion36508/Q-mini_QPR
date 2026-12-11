# SPDX-License-Identifier: Apache-2.0
import unittest
import torch
from qz1_v2.agent.episodic_store import SQLiteEpisodicStore
from qz1_v2.agent.model_50m import SingleAgent50MCortex,SingleAgentCortexConfig
from qz1_v2.agent.runtime import SingleAgentRuntime
from qz1_v2.agent.safety import HomeostasisSignals,SafetySignals


def small_cortex():
    c=SingleAgentCortexConfig(vocab_size=32,model_dim=16,num_layers=1,num_heads=2,
        key_dim=8,value_dim=8,ffn_dim=24,sensory_dim=4,vitals_dim=3,action_count=4)
    return SingleAgent50MCortex(c)


class AgentRuntimeTests(unittest.TestCase):
    def test_reflex_bypasses_cortex_entirely(self):
        r=SingleAgentRuntime(small_cortex())
        class MustNotRun(torch.nn.Module):
            def forward(self,*args,**kwargs): raise AssertionError("cortex must be bypassed")
        r.cortex=MustNotRun()
        step=r.step(torch.ones(1,2,dtype=torch.long),safety=SafetySignals(damage_level=1),
                    homeostasis=HomeostasisSignals())
        self.assertIsNone(step.cortex_output)
        self.assertEqual(step.bypass_reason,"reflex safety override")

    def test_one_agent_runtime_uses_opt_in_episodic_records(self):
        with SQLiteEpisodicStore() as store:
            r=SingleAgentRuntime(small_cortex(),episodic_store=store)
            r.store_experience([1,0,0],[1]*16,action="observe",outcome="ok",
                               prediction_error=.4,storage_consent=True)
            step=r.step(torch.ones(1,3,dtype=torch.long),safety=SafetySignals(),
                        homeostasis=HomeostasisSignals(),observation_embedding=[1,0,0])
            self.assertEqual(len(step.retrieved_episodes),1)
            self.assertIsNotNone(step.cortex_output)

    def test_storage_requires_explicit_consent(self):
        with SQLiteEpisodicStore() as store:
            r=SingleAgentRuntime(small_cortex(),episodic_store=store)
            with self.assertRaises(PermissionError):
                r.store_experience([1,0],[1]*16,action="x",outcome="y",
                                   prediction_error=.1,storage_consent=False)

    def test_runtime_rejects_multiple_agent_batch(self):
        r=SingleAgentRuntime(small_cortex())
        with self.assertRaisesRegex(ValueError,"single-agent runtime"):
            r.step(torch.ones(2,3,dtype=torch.long),safety=SafetySignals(),
                   homeostasis=HomeostasisSignals())


if __name__=="__main__": unittest.main()
