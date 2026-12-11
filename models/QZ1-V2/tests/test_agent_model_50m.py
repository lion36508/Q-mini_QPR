# SPDX-License-Identifier: Apache-2.0
import unittest
import torch
from qz1_v2.agent.model_50m import SingleAgent50MCortex,SingleAgentCortexConfig


class SingleAgent50MTests(unittest.TestCase):
    def test_default_parameter_count_is_50m_class(self):
        with torch.device("meta"):
            model=SingleAgent50MCortex()
        self.assertEqual(model.parameter_count(),49_992_266)
        self.assertEqual(len(model.blocks),16)

    def small(self):
        c=SingleAgentCortexConfig(vocab_size=32,model_dim=16,num_layers=2,
            num_heads=2,key_dim=8,value_dim=8,ffn_dim=24,sensory_dim=4,
            vitals_dim=3,action_count=4)
        return SingleAgent50MCortex(c)

    def test_forward_shapes_and_chunk_state_carry(self):
        torch.manual_seed(901)
        m=self.small(); x=torch.randint(0,32,(1,7))
        y=m(x,sensory=torch.randn(1,7,4),vitals=torch.randn(1,7,3))
        self.assertEqual(tuple(y.logits.shape),(1,7,32))
        self.assertEqual(tuple(y.action_logits.shape),(1,7,4))
        a=m(x[:,:3]); b=m(x[:,3:],initial_states=a.states); full=m(x)
        torch.testing.assert_close(torch.cat((a.logits,b.logits),1),full.logits,atol=2e-5,rtol=2e-5)
        for got,want in zip(b.states,full.states):
            torch.testing.assert_close(got,want,atol=2e-5,rtol=2e-5)

    def test_future_tokens_do_not_change_earlier_logits(self):
        torch.manual_seed(902); m=self.small().eval()
        x=torch.randint(0,32,(1,8)); z=x.clone(); z[:,5:]=torch.randint(0,32,(1,3))
        torch.testing.assert_close(m(x).logits[:,:5],m(z).logits[:,:5])

    def test_eos_resets_before_current_token_and_isolates_documents(self):
        torch.manual_seed(903); m=self.small().eval()
        x=torch.randint(0,32,(1,6)); eos=torch.zeros(1,6,dtype=torch.bool); eos[:,3]=True
        joined=m(x,eos_mask=eos); fresh=m(x[:,3:])
        torch.testing.assert_close(joined.logits[:,3:],fresh.logits,atol=2e-5,rtol=2e-5)

    def test_gradients_finite(self):
        m=self.small(); y=m(torch.randint(0,32,(1,5)))
        (y.logits.square().mean()+y.action_logits.square().mean()).backward()
        grads=[p.grad for p in m.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))


if __name__=="__main__": unittest.main()
