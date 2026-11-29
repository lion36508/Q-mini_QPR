from fractions import Fraction
# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.agenda import AgendaItem
    from qz1.qz1_unified_manifold import (
        CayleyMultiPoleMemory,
        ContactGaugeRefiner,
        QZ1CGCMConfig,
        QZ1UnifiedManifoldLM,
    )
    from qz1.scratchpad import ALUInstruction, RegisterRef
    from qz1.cognitive_training import CognitiveTargets
    from qz1.training import QMiniLDLTrainer, TrainerConfig
    from qz1.sheaf_consistency import CellularSheafConsistency
    from qz1.torch_memory import BlockCayleyDeltaMemory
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

    def test_neuromodulatory_gate_overrides_are_bounded_and_differentiable(self):
        torch.manual_seed(407)
        memory = BlockCayleyDeltaMemory(2, 4, 3)
        query = torch.randn(2, 5, 2, 4)
        key = torch.randn(2, 5, 2, 4)
        value = torch.randn(2, 5, 2, 3)
        alpha = torch.full((2, 5, 2), 0.6, requires_grad=True)
        beta = torch.full((2, 5, 2), 1.2, requires_grad=True)
        output, state = memory(
            query, key, value,
            alpha_override=alpha,
            beta_override=beta,
            return_state=True,
        )
        (output.square().mean() + state.square().mean()).backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertIsNotNone(alpha.grad)
        self.assertIsNotNone(beta.grad)
        self.assertTrue(torch.isfinite(alpha.grad).all())
        self.assertTrue(torch.isfinite(beta.grad).all())
        with self.assertRaises(ValueError):
            memory(
                query, key, value,
                alpha_override=torch.full((2, 5, 2), 1.1),
                beta_override=torch.ones(2, 5, 2),
            )

    def test_gain_scaling_keeps_learned_local_gate_gradients(self):
        torch.manual_seed(410)
        memory = BlockCayleyDeltaMemory(2, 4, 3)
        query = torch.randn(2, 5, 2, 4)
        key = torch.randn(2, 5, 2, 4)
        value = torch.randn(2, 5, 2, 3)
        alpha_scale = torch.full((2, 5, 2), 0.7, requires_grad=True)
        beta_shift = torch.full((2, 5, 2), 0.25, requires_grad=True)
        output, state = memory(
            query, key, value,
            alpha_scale=alpha_scale,
            beta_shift=beta_shift,
            return_state=True,
        )
        (output.square().mean() + state.square().mean()).backward()
        self.assertIsNotNone(memory.gate_weight.grad)
        self.assertIsNotNone(alpha_scale.grad)
        self.assertIsNotNone(beta_shift.grad)
        self.assertTrue(torch.isfinite(memory.gate_weight.grad).all())
        self.assertTrue(torch.isfinite(alpha_scale.grad).all())
        self.assertTrue(torch.isfinite(beta_shift.grad).all())

    def test_multipole_memory_rejects_nonfinite_hidden_and_initial_state(self):
        memory = CayleyMultiPoleMemory(16, 2, 4, 4, num_poles=2)
        hidden = torch.randn(1, 3, 16)
        bad_hidden = hidden.clone()
        bad_hidden[0, 1, 2] = float("nan")
        with self.assertRaisesRegex(ValueError, "hidden contains NaN or Inf"):
            memory(bad_hidden)
        bad_state = torch.zeros(1, 2, 4, 4)
        bad_state[0, 0, 0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "initial_states\\[0\\] contains NaN or Inf"):
            memory(hidden, initial_states=(bad_state, None))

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
class PhaseGatedSheafTests(unittest.TestCase):
    def test_explicit_phase_weights_control_sheaf_diffusion(self):
        torch.manual_seed(408)
        sheaf = CellularSheafConsistency(
            4, 8, 6, edges=((0, 1), (1, 2), (2, 3), (3, 0), (0, 2))
        )
        states = torch.randn(3, 4, 8)
        gates = torch.tensor(
            [[1.0, 0.8, 0.4, 0.2, 0.6]] * 3,
            requires_grad=True,
        )
        output = sheaf(states, edge_weights=gates)
        output.energy.sum().backward()
        self.assertIsNotNone(gates.grad)
        self.assertTrue(torch.isfinite(gates.grad).all())
        diffusion = sheaf.diffuse(
            states, steps=3, edge_weights=gates.detach()
        )
        self.assertTrue(torch.equal(diffusion.edge_weights, gates.detach()))
        self.assertTrue(bool((
            diffusion.energy_history[1:] <= diffusion.energy_history[:-1] + 1e-6
        ).all()))
        with self.assertRaises(ValueError):
            sheaf(states, edge_weights=torch.full((3, 5), -0.1))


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
        self.assertTrue(bool((result.energy_after <= result.energy_before + 1e-5).all()))
        self.assertLess(float(result.damping), 2.0)
        (result.state.square().mean() + result.action.square().mean()).backward()
        self.assertIsNotNone(refiner.gamma_raw.grad)
        self.assertTrue(torch.isfinite(refiner.gamma_raw.grad))
        with torch.no_grad():
            refiner.gamma_raw.fill_(100.0)
        self.assertLessEqual(float(refiner.damping), 2.0)


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1UnifiedManifoldTests(unittest.TestCase):
    def make_model(self, *, power_law_poles=0):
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
            power_law_poles=power_law_poles,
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
        self.assertEqual(tuple(result.phase_edge_gates.shape), (2, 5, 5))
        self.assertEqual(tuple(result.sheaf_energy_history.shape), (2, 2, 5))
        self.assertEqual(tuple(result.phase_binding.phases.shape), (2, 5, 4))
        self.assertEqual(tuple(result.phase_binding.natural_frequencies.shape), (2, 5, 4))
        self.assertEqual(tuple(result.phase_binding.coupling_matrix.shape), (2, 5, 4, 4))
        self.assertEqual(tuple(result.phase_binding.synchrony.shape), (2, 5))
        self.assertEqual(tuple(result.phase_binding.phase_weights.shape), (2, 5, 4, 4))
        self.assertEqual(tuple(result.phase_binding.bound_vectors.shape), (2, 5, 4, 16))
        self.assertEqual(tuple(result.neuromodulation.alpha_effective.shape), (2, 5, 2, 2))
        self.assertEqual(tuple(result.neuromodulation.beta_effective.shape), (2, 5, 2, 2))
        self.assertTrue(torch.isfinite(result.neuromodulation.contraction_bound).all())
        self.assertTrue(bool((result.neuromodulation.contraction_bound < 1.0).all()))
        self.assertTrue(bool((
            result.sheaf_energy_history[1:] <= result.sheaf_energy_history[:-1] + 1e-6
        ).all()))
        self.assertEqual(len(result.states), 1)
        self.assertEqual(len(result.multipole_states), 2)
        self.assertTrue(torch.isfinite(result.loss))
        self.assertTrue(torch.isfinite(result.cognitive_energy.total).all())
        result.joint_loss.backward()
        self.assertIsNotNone(model.base.core.token_embedding.weight.grad)
        self.assertTrue(torch.isfinite(model.base.core.token_embedding.weight.grad).all())
        self.assertIsNotNone(model.contact.gamma_raw.grad)
        self.assertTrue(torch.isfinite(model.contact.gamma_raw.grad))
        contact_action_grad = model.contact_action_projection.weight.grad
        self.assertIsNotNone(contact_action_grad)
        self.assertTrue(torch.isfinite(contact_action_grad).all())
        pole_gate_grad = model.cayley_multipole.pole_memories[0].gate_weight.grad
        self.assertIsNotNone(pole_gate_grad)
        self.assertTrue(torch.isfinite(pole_gate_grad).all())
        ach_grad = model.neuromodulator.ach_head.weight.grad
        self.assertIsNotNone(ach_grad)
        self.assertTrue(torch.isfinite(ach_grad).all())
        self.assertGreater(float(ach_grad.abs().sum()), 0.0)
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())
        expected_joint = result.loss + (
            result.cognitive_energy.total.mean() * model.config.cognitive_energy_weight
        )
        self.assertTrue(torch.allclose(result.joint_loss, expected_joint, atol=1e-6, rtol=1e-6))

    def test_padding_mask_freezes_cgcm_and_neuromodulator_states(self):
        torch.manual_seed(415)
        model = self.make_model(power_law_poles=2).eval()
        tokens = torch.randint(0, model.vocab_size, (2, 6))
        mask = torch.tensor([[True, True, True, False, False, False],
                             [True, True, True, True, True, True]])
        with torch.no_grad():
            padded = model(tokens, attention_mask=mask, return_states=True)
            alone = model(tokens[:1, :3], return_states=True)
        torch.testing.assert_close(padded.logits[0, :3], alone.logits[0],
                                   atol=3e-6, rtol=3e-6)
        for actual, expected in zip(padded.states, alone.states):
            torch.testing.assert_close(actual[0], expected[0], atol=3e-6, rtol=3e-6)
        for actual, expected in zip(padded.power_law_states, alone.power_law_states):
            torch.testing.assert_close(actual[0], expected[0], atol=3e-6, rtol=3e-6)
        for actual, expected in zip(padded.multipole_states, alone.multipole_states):
            torch.testing.assert_close(actual[0], expected[0], atol=3e-6, rtol=3e-6)
        for name in ("fast_error", "slow_error", "error_variance"):
            torch.testing.assert_close(
                getattr(padded.neuromodulation.final_state, name)[0],
                getattr(alone.neuromodulation.final_state, name)[0],
                atol=3e-6, rtol=3e-6,
            )
        torch.testing.assert_close(
            padded.neuromodulation.final_previous_uncertainty[0],
            alone.neuromodulation.final_previous_uncertainty[0],
            atol=3e-6, rtol=3e-6,
        )

    def test_future_token_cannot_change_earlier_outputs(self):
        torch.manual_seed(405)
        model = self.make_model().eval()
        first = torch.tensor([[1, 2, 3, 4, 5]])
        changed_future = first.clone()
        changed_future[0, 4] = 17
        with torch.no_grad():
            left = model(first, return_states=True)
            right = model(changed_future, return_states=True)
        self.assertTrue(torch.allclose(
            left.logits[:, :4], right.logits[:, :4], atol=1e-6, rtol=1e-6
        ))
        self.assertTrue(torch.allclose(
            left.hidden_states[:, :4], right.hidden_states[:, :4], atol=1e-6, rtol=1e-6
        ))
        self.assertTrue(torch.allclose(
            left.control.action_logits[:, :4],
            right.control.action_logits[:, :4],
            atol=1e-6, rtol=1e-6,
        ))
        self.assertTrue(torch.allclose(
            left.phase_binding.phases[:, :4],
            right.phase_binding.phases[:, :4],
            atol=1e-6, rtol=1e-6,
        ))
        self.assertTrue(torch.allclose(
            left.sheaf_energy[:, :4], right.sheaf_energy[:, :4],
            atol=1e-6, rtol=1e-6,
        ))
        self.assertTrue(torch.allclose(
            left.contact.action[:, :4], right.contact.action[:, :4],
            atol=1e-6, rtol=1e-6,
        ))

    def test_batch_items_do_not_interact_with_each_other(self):
        torch.manual_seed(414)
        model = self.make_model().eval()
        first = torch.randint(0, model.vocab_size, (1, 5))
        second = torch.randint(0, model.vocab_size, (1, 5))
        with torch.no_grad():
            alone = model(first)
            together = model(torch.cat((first, second), dim=0))
        self.assertTrue(torch.allclose(
            alone.logits[0], together.logits[0], atol=1e-6, rtol=1e-6
        ))
        self.assertTrue(torch.allclose(
            alone.hidden_states[0], together.hidden_states[0], atol=1e-6, rtol=1e-6
        ))

    def test_chunked_forward_matches_full_model_with_all_recurrent_states(self):
        torch.manual_seed(411)
        model = self.make_model(power_law_poles=2).eval()
        tokens = torch.randint(0, model.vocab_size, (2, 8))
        with torch.no_grad():
            full = model(tokens, return_states=True)
            first = model(tokens[:, :3], return_states=True)
            second = model(
                tokens[:, 3:],
                initial_states=first.states,
                initial_power_law_states=first.power_law_states,
                initial_multipole_states=first.multipole_states,
                initial_neuromod_state=first.neuromodulation.final_state,
                initial_previous_uncertainty=first.neuromodulation.final_previous_uncertainty,
                return_states=True,
            )
        self.assertTrue(torch.allclose(
            full.logits[:, 3:], second.logits, atol=2e-6, rtol=2e-6
        ))
        self.assertTrue(torch.allclose(
            full.hidden_states[:, 3:], second.hidden_states, atol=2e-6, rtol=2e-6
        ))
        for left, right in zip(full.states, second.states):
            self.assertTrue(torch.allclose(left, right, atol=2e-6, rtol=2e-6))
        self.assertEqual(len(full.power_law_states), 1)
        self.assertEqual(len(second.power_law_states), 1)
        for left, right in zip(full.power_law_states, second.power_law_states):
            self.assertTrue(torch.allclose(left, right, atol=2e-6, rtol=2e-6))
        for left, right in zip(full.multipole_states, second.multipole_states):
            self.assertTrue(torch.allclose(left, right, atol=2e-6, rtol=2e-6))
        for name in ("fast_error", "slow_error", "error_variance"):
            self.assertTrue(torch.allclose(
                getattr(full.neuromodulation.final_state, name),
                getattr(second.neuromodulation.final_state, name),
                atol=2e-6, rtol=2e-6,
            ))
        self.assertTrue(torch.allclose(
            full.neuromodulation.final_previous_uncertainty,
            second.neuromodulation.final_previous_uncertainty,
            atol=2e-6, rtol=2e-6,
        ))

    def test_existing_trainer_runs_one_cgcm_optimizer_step(self):
        torch.manual_seed(413)
        model = self.make_model()
        trainer = QMiniLDLTrainer(
            model,
            TrainerConfig(
                learning_rate=1e-3,
                weight_decay=0.0,
                scheduler="constant",
                require_cognitive_targets=True,
            ),
            tokenizer_fingerprint="cgcm-test-tokenizer",
            dataset_fingerprint="cgcm-test-data",
        )
        tokens = torch.randint(0, model.vocab_size, (2, 5))
        targets = CognitiveTargets(actions=torch.zeros((2, 5), dtype=torch.long))
        summary = trainer.train(
            [{"input_ids": tokens, "labels": tokens, "cognitive_targets": targets}],
            max_steps=1,
        )
        self.assertEqual(summary.final_step, 1)
        self.assertEqual(summary.batches_processed, 1)
        self.assertTrue(torch.isfinite(torch.tensor(summary.last_metrics.loss)))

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

        bool_result = scratchpad.execute(
            ALUInstruction("SET", True, RegisterRef(2))
        )
        fraction_result = scratchpad.execute(
            ALUInstruction("SET", Fraction(7, 3), RegisterRef(3))
        )
        mixed = model.inject_alu_results([result, bool_result, fraction_result])
        self.assertEqual(tuple(mixed.hidden.shape), (3, 16))
        self.assertTrue(torch.isfinite(mixed.hidden).all())
        mixed.hidden.square().mean().backward()
        boolean_grad = model.boolean_embedding.weight.grad
        self.assertIsNotNone(boolean_grad)
        self.assertTrue(torch.isfinite(boolean_grad).all())
        self.assertGreater(float(boolean_grad.abs().sum()), 0.0)

    def test_swr_replay_retains_bootstrap_value(self):
        model = self.make_model()
        model.record_wake_transition(torch.ones(model.model_dim), 0, 1.0, 0.2, 0.7)
        model.record_wake_transition(torch.zeros(model.model_dim), 1, 0.5, 0.3, 0.4)
        sampled = model.sample_sleep_replay(4, generator=torch.Generator().manual_seed(406))
        self.assertEqual(tuple(sampled.next_values.shape), (4,))
        self.assertEqual(tuple(sampled.returns.shape), (4,))
        self.assertTrue(torch.isfinite(sampled.importance_weights).all())

    def test_anchor_loss_rollback_restores_all_parameters_and_fisher_state(self):
        model = self.make_model()
        parameters = tuple(model.parameters())
        with torch.no_grad():
            parameters[0].zero_()
        original = [parameter.detach().clone() for parameter in parameters]
        gradients = []
        for index, parameter in enumerate(parameters):
            gradient = torch.zeros((1, *parameter.shape), dtype=parameter.dtype)
            if index == 0:
                gradient.fill_(1.0)
            gradients.append(gradient)

        calls = {"count": 0, "observed_parameter_commit": False}
        def anchor_loss():
            calls["count"] += 1
            if calls["count"] == 2:
                calls["observed_parameter_commit"] = not torch.equal(parameters[0], original[0])
            return torch.tensor(0.0 if calls["count"] == 1 else 1.0)

        report = model.consolidate_sleep(
            gradients,
            advantages=torch.tensor([2.0]),
            importance_weights=torch.ones(1),
            scales=[1.0] * len(parameters),
            anchor_loss_fn=anchor_loss,
            maximum_anchor_increase=0.0,
            rollback_attempts=3,
            generator=torch.Generator().manual_seed(409),
        )
        self.assertFalse(report.accepted)
        self.assertEqual(report.attempts, 3)
        self.assertTrue(calls["observed_parameter_commit"])
        for parameter, saved in zip(parameters, original):
            self.assertTrue(torch.equal(parameter, saved))
        fisher_state = model._get_fisher_consolidator().state_dict()
        self.assertTrue(all(torch.count_nonzero(value) == 0 for value in fisher_state["fisher"]))
        self.assertTrue(all(torch.count_nonzero(value) == 0 for value in fisher_state["shadow_residual"]))

    def test_anchor_evaluator_exception_rolls_back_model_and_fisher(self):
        model = self.make_model()
        parameters = tuple(model.parameters())
        with torch.no_grad():
            parameters[0].zero_()
        original = [parameter.detach().clone() for parameter in parameters]
        gradients = []
        for index, parameter in enumerate(parameters):
            gradient = torch.zeros((1, *parameter.shape), dtype=parameter.dtype)
            if index == 0:
                gradient.fill_(1.0)
            gradients.append(gradient)

        calls = {"count": 0}
        def anchor_loss():
            calls["count"] += 1
            if calls["count"] == 1:
                return torch.tensor(0.0)
            raise RuntimeError("synthetic anchor failure")

        with self.assertRaisesRegex(RuntimeError, "synthetic anchor failure"):
            model.consolidate_sleep(
                gradients,
                advantages=torch.tensor([2.0]),
                importance_weights=torch.ones(1),
                scales=[1.0] * len(parameters),
                anchor_loss_fn=anchor_loss,
                rollback_attempts=2,
                generator=torch.Generator().manual_seed(412),
            )
        for parameter, saved in zip(parameters, original):
            self.assertTrue(torch.equal(parameter, saved))
        fisher_state = model._get_fisher_consolidator().state_dict()
        self.assertTrue(all(torch.count_nonzero(value) == 0 for value in fisher_state["fisher"]))
        self.assertTrue(all(torch.count_nonzero(value) == 0 for value in fisher_state["shadow_residual"]))

    def test_checkpoint_metadata_is_separate_from_v4(self):
        model = self.make_model()
        metadata = model.checkpoint_metadata()
        self.assertEqual(metadata["format"], "qz1-cgcm-unified-v1")
        self.assertEqual(metadata["base_format"], "qmini-ldl-v4")
        self.assertEqual(metadata["config"]["base"]["vocab_size"], 37)
        self.assertEqual(len(metadata["config_sha256"]), 64)
        model.load_base_state_dict(model.base.state_dict(), strict=True)

    def test_checkpoint_round_trip_preserves_alu_replay_and_fisher_state(self):
        model = self.make_model()
        model.eval()
        tokens = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            expected_logits = model(tokens).logits
        model.runtime.scratchpad.execute_program([
            ALUInstruction("SET", 1, RegisterRef(0)),
            ALUInstruction("SET", 3, RegisterRef(1)),
            ALUInstruction("DIV", RegisterRef(0), RegisterRef(2), RegisterRef(1)),
        ])
        model.runtime.enqueue_internal_task(
            AgendaItem("first", "Review phase binding", 0.8)
        )
        model.runtime.enqueue_internal_task(
            AgendaItem("second", "Review contact flow", 0.8)
        )
        first_halt = model.runtime.observe_thinking_step(0.01, 0.005)
        self.assertFalse(first_halt.halt)
        model.record_wake_transition(torch.ones(model.model_dim), 1, 1.5, 0.2, 0.8)
        fisher = model._get_fisher_consolidator()
        fisher.fisher[0].fill_(0.125)
        fisher.shadow_residual[0].fill_(-0.25)
        payload = model.checkpoint_payload()

        restored = self.make_model().eval()
        restored.load_checkpoint_payload(payload)
        with torch.no_grad():
            actual_logits = restored(tokens).logits
        self.assertTrue(torch.allclose(expected_logits, actual_logits, atol=1e-6, rtol=1e-6))
        self.assertEqual(restored.runtime.scratchpad.read(RegisterRef(0)), 1)
        self.assertEqual(restored.runtime.scratchpad.read(RegisterRef(2)), Fraction(1, 3))
        self.assertEqual(restored.runtime.scratchpad.version, model.runtime.scratchpad.version)
        self.assertEqual(len(restored.sleep_replay), 1)
        restored_first = restored.runtime.next_internal_task()
        restored_second = restored.runtime.next_internal_task()
        self.assertEqual(restored_first.item.item_id, "first")
        self.assertEqual(restored_second.item.item_id, "second")
        second_halt = restored.runtime.observe_thinking_step(0.01, 0.005)
        self.assertTrue(second_halt.halt)
        restored_fisher = restored._get_fisher_consolidator().state_dict()
        self.assertTrue(torch.equal(restored_fisher["fisher"][0], fisher.fisher[0]))
        self.assertTrue(torch.equal(
            restored_fisher["shadow_residual"][0], fisher.shadow_residual[0]
        ))

    def test_checkpoint_rejects_configuration_mismatch(self):
        model = self.make_model()
        payload = model.checkpoint_payload()
        other = self.make_model()
        payload["metadata"]["config_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            other.load_checkpoint_payload(payload)

    def test_checkpoint_tensor_failure_rolls_back_partial_parameter_load(self):
        source = self.make_model()
        destination = self.make_model()
        with torch.no_grad():
            source.base.core.token_embedding.weight.add_(0.5)
        original = {
            name: parameter.detach().clone()
            for name, parameter in destination.named_parameters()
        }
        payload = source.checkpoint_payload()
        tensor_keys = [
            key for key, value in payload["model_state"].items()
            if isinstance(value, torch.Tensor)
        ]
        last_key = tensor_keys[-1]
        last_value = payload["model_state"][last_key]
        payload["model_state"][last_key] = last_value.reshape(-1)[:-1]

        with self.assertRaises(RuntimeError):
            destination.load_checkpoint_payload(payload)
        for name, parameter in destination.named_parameters():
            self.assertTrue(torch.equal(parameter, original[name]))
        self.assertEqual(destination.runtime.scratchpad.version, 0)
        self.assertEqual(len(destination.sleep_replay), 0)


if __name__ == "__main__":
    unittest.main()
