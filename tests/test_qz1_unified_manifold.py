# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.qz1_unified_manifold import (
        CayleyMultiPoleMemory,
        ContactGaugeRefiner,
        QZ1CGCMConfig,
        QZ1UnifiedManifoldLM,
    )
    from qz1.scratchpad import ALUInstruction, RegisterRef
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class CayleyMultiPoleMemoryTests(unittest.TestCase):
    def test_poles_have_independent_states_and_log_grid_weights(self):
        torch.manual_seed(401)
        memory = CayleyMultiPoleMemory(
            16, 2, 4, 4, num_poles=3, lambda_min=0.02, lambda_max=0.8
        )
        hidden = torch.randn(2, 6, 16)
        result = memory(hidden, return_state=True)
        self.assertEqual(tuple(result.output.shape), (2, 6, 16))
        self.assertEqual(len(result.states), 3)
        self.assertEqual(tuple(result.states[0].shape), (2, 2, 4, 4))
        self.assertTrue(bool((result.rates[1:] > result.rates[:-1]).all()))
        self.assertTrue(torch.allclose(
            result.mixture_weights.sum(dim=-1),
            torch.ones(2, 6),
            atol=1e-6,
            rtol=1e-6,
        ))
        self.assertTrue(torch.isfinite(result.output).all())

    def test_recurrent_poles_continue_across_chunks(self):
        torch.manual_seed(402)
        memory = CayleyMultiPoleMemory(16, 2, 4, 4, num_poles=3).eval()
        hidden = torch.randn(2, 9, 16)
        full = memory(hidden, return_state=True)
        first = memory(hidden[:, :4], return_state=True)
        second = memory(hidden[:, 4:], initial_states=first.states, return_state=True)
        joined = torch.cat((first.output, second.output), dim=1)
        self.assertTrue(torch.allclose(joined, full.output, atol=2e-6, rtol=2e-6))
        for left, right in zip(full.states, second.states):
            self.assertTrue(torch.allclose(left, right, atol=2e-6, rtol=2e-6))


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class ContactGaugeTests(unittest.TestCase):
    def test_contact_rk4_is_finite_and_gamma_is_trainable(self):
        torch.manual_seed(403)
        refiner = ContactGaugeRefiner(12, steps=4, step_size=0.03)
        state = torch.randn(2, 5, 12, requires_grad=True)
        goal = torch.randn(2, 5, 12)
        result = refiner(state, goal)
        self.assertEqual(tuple(result.state.shape), (2, 5, 12))
        self.assertEqual(tuple(result.action.shape), (2, 5))
        self.assertTrue(torch.isfinite(result.state).all())
        self.assertTrue(torch.isfinite(result.action).all())
        (result.state.square().mean() + result.action.square().mean()).backward()
        self.assertIsNotNone(refiner.gamma_raw.grad)
        self.assertTrue(torch.isfinite(refiner.gamma_raw.grad))


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1UnifiedManifoldTests(unittest.TestCase):
    def make_model(self):
        base = QMiniLDLV4Config(
            vocab_size=37,
            model_dim=16,
            num_layers=1,
            num_heads=2,
            key_dim=4,
            value_dim=4,
            ffn_multiplier=1.5,
            register_count=8,
            numeric_max_digits=8,
            power_law_poles=0,
            dropout=0.0,
        )
        return QZ1UnifiedManifoldLM(
            QZ1CGCMConfig(
                base=base,
                multipole_count=2,
                lambda_min=0.02,
                lambda_max=0.5,
                contact_steps=2,
                topology_diffusion_steps=1,
            )
        )

    def test_forward_loss_and_all_manifold_outputs(self):
        torch.manual_seed(404)
        model = self.make_model()
        tokens = torch.randint(0, model.vocab_size, (2, 5))
        result = model(tokens, labels=tokens, return_states=True)
        self.assertEqual(tuple(result.logits.shape), (2, 5, model.vocab_size))
        self.assertEqual(tuple(result.hidden_states.shape), (2, 5, 16))
        self.assertEqual(tuple(result.sheaf_energy.shape), (2, 5))
        self.assertEqual(tuple(result.bridge_energy.shape), (2, 5))
        self.assertEqual(tuple(result.phase_edge_gates.shape), (10, 5))
        self.assertEqual(len(result.states), 1)
        self.assertEqual(len(result.multipole_states), 2)
        self.assertTrue(torch.isfinite(result.loss))
        self.assertTrue(torch.isfinite(result.cognitive_energy.total).all())
        result.joint_loss.backward()
        self.assertIsNotNone(model.base.core.token_embedding.weight.grad)
        self.assertTrue(torch.isfinite(model.base.core.token_embedding.weight.grad).all())
        self.assertIsNotNone(model.contact.gamma_raw.grad)
        self.assertTrue(torch.isfinite(model.contact.gamma_raw.grad))

    def test_future_token_cannot_change_earlier_outputs(self):
        torch.manual_seed(405)
        model = self.make_model().eval()
        first = torch.tensor([[1, 2, 3, 4, 5]])
        changed_future = first.clone()
        changed_future[0, 4] = 17
        with torch.no_grad():
            left = model(first)
            right = model(changed_future)
        self.assertTrue(torch.allclose(
            left.logits[:, :4], right.logits[:, :4], atol=1e-6, rtol=1e-6
        ))
        self.assertTrue(torch.allclose(
            left.hidden_states[:, :4], right.hidden_states[:, :4], atol=1e-6, rtol=1e-6
        ))

    def test_runtime_exact_result_reaches_base_and_multipole_memory(self):
        model = self.make_model()
        scratchpad = model.runtime.scratchpad
        scratchpad.execute(ALUInstruction("SET", 145, RegisterRef(0)))
        result = scratchpad.execute(ALUInstruction("SET", 27, RegisterRef(1)))
        injected = model.inject_alu_results([result])
        self.assertEqual(tuple(injected.hidden.shape), (1, 16))
        self.assertEqual(len(injected.base_states), 1)
        self.assertEqual(len(injected.multipole_states), 2)
        self.assertTrue(torch.isfinite(injected.hidden).all())

    def test_swr_replay_retains_bootstrap_value(self):
        model = self.make_model()
        model.record_wake_transition(torch.ones(4), 0, 1.0, 0.2, 0.7)
        model.record_wake_transition(torch.zeros(4), 1, 0.5, 0.3, 0.4)
        sampled = model.sample_sleep_replay(4, generator=torch.Generator().manual_seed(406))
        self.assertEqual(tuple(sampled.next_values.shape), (4,))
        self.assertEqual(tuple(sampled.returns.shape), (4,))
        self.assertTrue(torch.isfinite(sampled.importance_weights).all())

    def test_checkpoint_metadata_is_separate_from_v4(self):
        model = self.make_model()
        metadata = model.checkpoint_metadata()
        self.assertEqual(metadata["format"], "qz1-cgcm-unified-v1")
        self.assertEqual(metadata["base_format"], "qmini-ldl-v4")
        self.assertEqual(metadata["vocab_size"], 37)
        model.load_base_state_dict(model.base.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
