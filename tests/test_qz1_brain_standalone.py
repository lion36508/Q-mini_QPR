# SPDX-License-Identifier: Apache-2.0
"""Standalone tests for the environment-agnostic Phase 1 brain."""

from __future__ import annotations

import subprocess
import sys
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from qmini.core.interface import BrainConfig, SensoryPacket
    from qmini.core.qz1_brain import QZ1CognitiveBrain
    from qmini.memory.plasticity_hook import PlasticityHook
    from qmini.training import BrainPredictiveTrainer


def make_config(
    d_obs: int = 5,
    d_act: int = 3,
    d_vit: int = 4,
    *,
    enable_multi_pole: bool = False,
    enable_neuromod: bool = True,
    enable_topological: bool = False,
    enable_contact_loop: bool = False,
) -> BrainConfig:
    return BrainConfig(
        d_obs=d_obs,
        d_act=d_act,
        d_vit=d_vit,
        d_alu=7,
        d_model=16,
        num_layers=2,
        num_heads=2,
        key_dim=4,
        value_dim=4,
        dropout=0.0,
        enable_multi_pole=enable_multi_pole,
        enable_neuromod=enable_neuromod,
        enable_topological=enable_topological,
        enable_contact_loop=enable_contact_loop,
    )


def make_packet(
    obs: torch.Tensor,
    action: torch.Tensor,
    vitals: torch.Tensor,
    reset: torch.Tensor | None = None,
    alu: torch.Tensor | None = None,
) -> SensoryPacket:
    if alu is None:
        alu = torch.randn(obs.shape[0], obs.shape[1], 7, dtype=obs.dtype)
    return SensoryPacket(
        obs=obs,
        prev_action=action,
        vitals=vitals,
        alu_feedback=alu,
        episode_reset=reset,
    )


@unittest.skipIf(torch is None, "PyTorch optional extra is not installed")
class TestQZ1BrainStandalone(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(23)


    def test_contact_loop_does_not_import_language_model_composite(self) -> None:
        script = r"""
import sys
from qmini.core.interface import BrainConfig
from qmini.core.qz1_brain import QZ1CognitiveBrain

config = BrainConfig(
    d_obs=5, d_act=3, d_vit=4, d_alu=7,
    d_model=16, num_layers=1, num_heads=2,
    key_dim=4, value_dim=4, enable_contact_loop=True,
)
brain = QZ1CognitiveBrain(config)
assert "qz1.qz1_unified_manifold" not in sys.modules
assert "qz1.language_model" not in sys.modules
assert "qmini.bridge.language_bridge" not in sys.modules
"""
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_zero_environment_coupling(self) -> None:
        self.assertNotIn("qmini.sandbox", sys.modules)
        self.assertNotIn("qmini.environment", sys.modules)
        for dimensions in ((5, 3, 4), (9, 2, 6), (3, 7, 2)):
            d_obs, d_act, d_vit = dimensions
            brain = QZ1CognitiveBrain(make_config(d_obs, d_act, d_vit))
            packet = make_packet(
                torch.randn(2, 3, d_obs),
                torch.randn(2, 3, d_act),
                torch.randn(2, 3, d_vit),
            )
            output = brain(packet)
            self.assertEqual(tuple(output.pred_next_obs.shape), (2, 3, d_obs))
            self.assertEqual(tuple(output.pred_next_vit.shape), (2, 3, d_vit))
            self.assertEqual(tuple(output.action_logits.shape), (2, 3, d_act))
            self.assertEqual(tuple(output.exec_policy.shape), (2, 3, 3))
            self.assertEqual(set(output.alu_cmd_logits), {"op", "src1", "src2", "dst"})
            self.assertNotIn("token_embedding", dict(brain.named_modules()))
            self.assertFalse(any("lm_head" in name for name, _ in brain.named_modules()))

    def test_strict_causality_zero_future_leak(self) -> None:
        brain = QZ1CognitiveBrain(make_config()).eval()
        obs = torch.randn(2, 6, 5)
        actions = torch.randn(2, 6, 3)
        vitals = torch.randn(2, 6, 4)
        alu = torch.randn(2, 6, 7)
        original = make_packet(obs, actions, vitals, alu=alu)
        changed_obs = obs.clone()
        changed_obs[:, 3:] = torch.randn_like(changed_obs[:, 3:]) * 100.0
        changed = make_packet(changed_obs, actions, vitals, alu=alu)

        with torch.no_grad():
            left = brain(original)
            right = brain(changed)

        for name in ("pred_next_obs", "pred_next_vit", "action_logits", "exec_policy", "uncertainty"):
            a = getattr(left, name)[:, :3]
            b = getattr(right, name)[:, :3]
            self.assertTrue(
                torch.allclose(a, b, atol=1.0e-5, rtol=0.0),
                f"future observation leaked into earlier {name}",
            )
        for key in left.alu_cmd_logits:
            self.assertTrue(torch.allclose(
                left.alu_cmd_logits[key][:, :3],
                right.alu_cmd_logits[key][:, :3],
                atol=1.0e-5,
                rtol=0.0,
            ))

    def test_episode_reset_clean_memory(self) -> None:
        brain = QZ1CognitiveBrain(make_config()).eval()
        batch, time, reset_at = 2, 6, 3
        obs_a = torch.randn(batch, time, 5)
        obs_b = obs_a.clone()
        obs_b[:, :reset_at] = torch.randn_like(obs_b[:, :reset_at]) * 50.0
        actions = torch.randn(batch, time, 3)
        actions_b = actions.clone()
        actions_b[:, : reset_at + 1] = torch.randn_like(
            actions_b[:, : reset_at + 1]
        ) * 50.0
        vitals = torch.randn(batch, time, 4)
        vitals_b = vitals.clone()
        vitals_b[:, :reset_at] = torch.randn_like(
            vitals_b[:, :reset_at]
        ) * 50.0
        reset = torch.zeros(batch, time, dtype=torch.bool)
        reset[:, reset_at] = True

        alu = torch.randn(batch, time, 7)
        alu_b = alu.clone()
        alu_b[:, : reset_at + 1] = torch.randn_like(
            alu_b[:, : reset_at + 1]
        ) * 50.0
        with torch.no_grad():
            out_a = brain(make_packet(obs_a, actions, vitals, reset, alu))
            out_b = brain(make_packet(obs_b, actions_b, vitals_b, reset, alu_b))

        self.assertTrue(torch.allclose(
            out_a.pred_next_obs[:, reset_at:],
            out_b.pred_next_obs[:, reset_at:],
            atol=1.0e-5,
            rtol=0.0,
        ))
        self.assertTrue(torch.allclose(
            out_a.pred_next_vit[:, reset_at:],
            out_b.pred_next_vit[:, reset_at:],
            atol=1.0e-5,
            rtol=0.0,
        ))
        self.assertTrue(torch.allclose(
            out_a.action_logits[:, reset_at:],
            out_b.action_logits[:, reset_at:],
            atol=1.0e-5,
            rtol=0.0,
        ))


    def test_episode_reset_hard_clears_contaminated_memory(self) -> None:
        from qz1.neuromodulation import NeuromodulatorState

        config = make_config(enable_multi_pole=True, enable_topological=True)
        brain = QZ1CognitiveBrain(config).eval()
        first_packet = make_packet(
            torch.randn(2, 2, config.d_obs),
            torch.randn(2, 2, config.d_act),
            torch.randn(2, 2, config.d_vit),
        )
        with torch.no_grad():
            first = brain(first_packet)

        contaminated = dict(first.memory_state)
        contaminated["layer_states"] = tuple(
            torch.full_like(value, float("nan"))
            for value in contaminated["layer_states"]
        )
        contaminated["power_law_states"] = tuple(
            torch.full_like(value, float("nan"))
            for value in contaminated["power_law_states"]
        )
        contaminated["neuromod_states"] = tuple(
            NeuromodulatorState(
                fast_error=torch.full_like(value.fast_error, float("nan")),
                slow_error=torch.full_like(value.slow_error, float("nan")),
                error_variance=torch.full_like(value.error_variance, float("nan")),
            )
            for value in contaminated["neuromod_states"]
        )
        contaminated["previous_uncertainty"] = torch.full_like(
            contaminated["previous_uncertainty"], float("nan")
        )
        contaminated["last_pred_next_obs"] = torch.full_like(
            contaminated["last_pred_next_obs"], float("nan")
        )
        contaminated["last_pred_next_vit"] = torch.full_like(
            contaminated["last_pred_next_vit"], float("nan")
        )
        contaminated["phase_state"] = torch.full_like(
            contaminated["phase_state"], float("nan")
        )

        reset = torch.ones(2, 1, dtype=torch.bool)
        reset_packet = make_packet(
            torch.randn(2, 1, config.d_obs),
            torch.randn(2, 1, config.d_act),
            torch.randn(2, 1, config.d_vit),
            reset,
        )
        with torch.no_grad():
            output = brain(reset_packet, memory_state=contaminated)

        for value in (
            output.pred_next_obs,
            output.pred_next_vit,
            output.action_logits,
            output.exec_policy,
            output.uncertainty,
        ):
            self.assertTrue(torch.isfinite(value).all())
        memory = output.memory_state
        for value in memory["layer_states"] + memory["power_law_states"]:
            self.assertTrue(torch.isfinite(value).all())
        for value in memory["neuromod_states"]:
            self.assertTrue(torch.isfinite(value.fast_error).all())
            self.assertTrue(torch.isfinite(value.slow_error).all())
            self.assertTrue(torch.isfinite(value.error_variance).all())
        self.assertTrue(torch.isfinite(memory["previous_uncertainty"]).all())
        self.assertTrue(torch.isfinite(memory["last_pred_next_obs"]).all())
        self.assertTrue(torch.isfinite(memory["last_pred_next_vit"]).all())
        self.assertTrue(torch.isfinite(memory["phase_state"]).all())


    def test_vitals_prediction_error_drives_intrinsic_surprise(self) -> None:
        brain = QZ1CognitiveBrain(
            make_config(enable_neuromod=False)
        ).eval()
        packet = SensoryPacket(
            obs=torch.randn(2, 1, 5),
            prev_action=torch.zeros(2, 1, 3),
            vitals=torch.randn(2, 1, 4),
        )
        matched_state = brain.initial_memory_state(2)
        matched_state["last_pred_next_obs"] = packet.obs[:, 0].clone()
        matched_state["last_pred_next_vit"] = packet.vitals[:, 0].clone()
        matched_state["has_last_prediction"] = torch.ones(
            2, dtype=torch.bool
        )
        mismatched_state = dict(matched_state)
        mismatched_state["last_pred_next_vit"] = (
            packet.vitals[:, 0] + 20.0
        )

        with torch.no_grad():
            matched = brain(packet, memory_state=matched_state)
            mismatched = brain(packet, memory_state=mismatched_state)

        self.assertTrue(torch.allclose(
            matched.aux_losses["prediction_surprise"][:, 0],
            torch.nn.functional.softplus(
                brain.vitals_stress_head(
                    brain.vitals_stress_norm(packet.vitals[:, 0])
                )
            ).squeeze(-1),
            atol=1.0e-5,
            rtol=1.0e-5,
        ))
        self.assertTrue(bool((
            mismatched.aux_losses["prediction_surprise"]
            > matched.aux_losses["prediction_surprise"]
        ).all()))
        self.assertTrue(bool((
            mismatched.uncertainty > matched.uncertainty
        ).all()))
        self.assertTrue(torch.allclose(
            mismatched.memory_state["last_pred_next_vit"],
            mismatched.pred_next_vit[:, -1],
            atol=0.0,
            rtol=0.0,
        ))


    def test_sequence_predictive_loss_shifts_targets_and_masks_episode_boundaries(self) -> None:
        brain = QZ1CognitiveBrain(make_config()).eval()
        packet = SensoryPacket(
            obs=torch.randn(1, 4, 5),
            prev_action=torch.zeros(1, 4, 3),
            vitals=torch.randn(1, 4, 4),
            episode_reset=torch.tensor([[False, False, True, False]]),
        )
        with torch.no_grad():
            output = brain(packet)

        # Only transition 2 -> 3 is valid: transition 1 -> 2 crosses a reset,
        # and transition 0 -> 1 is removed by the caller's validity mask.
        valid = torch.tensor([[False, True, True, True]])
        actual = brain.compute_sequence_self_supervised_loss(
            output, packet, valid_mask=valid
        )
        expected_obs = torch.nn.functional.smooth_l1_loss(
            output.pred_next_obs[:, 2],
            packet.obs[:, 3],
        )
        expected_vitals = torch.nn.functional.smooth_l1_loss(
            output.pred_next_vit[:, 2],
            packet.vitals[:, 3],
        )
        torch.testing.assert_close(actual, expected_obs + expected_vitals)

    def test_sequence_predictive_loss_returns_differentiable_zero_without_transitions(self) -> None:
        brain = QZ1CognitiveBrain(make_config())
        packet = SensoryPacket(
            obs=torch.randn(2, 1, 5),
            prev_action=torch.zeros(2, 1, 3),
            vitals=torch.randn(2, 1, 4),
        )
        output = brain(packet)
        loss = brain.compute_sequence_self_supervised_loss(output, packet)
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(
            parameter.grad is not None
            for parameter in brain.parameters()
        ))

    def test_numerical_and_grad_health(self) -> None:
        brain = QZ1CognitiveBrain(make_config())
        zero_packet = SensoryPacket(
            obs=torch.zeros(2, 4, 5),
            prev_action=torch.zeros(2, 4, 3),
            vitals=torch.zeros(2, 4, 4),
        )
        zero_output = brain(zero_packet)
        for value in (
            zero_output.pred_next_obs,
            zero_output.pred_next_vit,
            zero_output.action_logits,
            zero_output.exec_policy,
            zero_output.uncertainty,
        ):
            self.assertTrue(torch.isfinite(value).all())

        extreme_packet = SensoryPacket(
            obs=torch.full((2, 4, 5), 1.0e30),
            prev_action=torch.full((2, 4, 3), -1.0e30),
            vitals=torch.full((2, 4, 4), 1.0e30),
        )
        extreme_output = brain(extreme_packet)
        for value in (
            extreme_output.pred_next_obs,
            extreme_output.pred_next_vit,
            extreme_output.action_logits,
            extreme_output.exec_policy,
            extreme_output.uncertainty,
        ):
            self.assertTrue(torch.isfinite(value).all())

        targets_obs = torch.randn(2, 4, 5)
        targets_vitals = torch.randn(2, 4, 4)
        loss = brain.compute_self_supervised_loss(
            zero_output, targets_obs, targets_vitals
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in brain.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients, "expected at least one trainable gradient")
        self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))


    def test_predictive_trainer_updates_brain_from_unlabeled_sensory_sequence(self) -> None:
        brain = QZ1CognitiveBrain(make_config())
        trainer = BrainPredictiveTrainer(
            brain, learning_rate=1.0e-3, weight_decay=0.0
        )
        packet = SensoryPacket(
            obs=torch.randn(2, 5, 5),
            prev_action=torch.randn(2, 5, 3),
            vitals=torch.randn(2, 5, 4),
        )
        before = brain.next_obs_head.weight.detach().clone()
        report = trainer.train_step(packet)
        self.assertEqual(report.step, 1)
        self.assertEqual(report.valid_transitions, 8)
        self.assertTrue(torch.isfinite(torch.tensor(report.loss)))
        self.assertTrue(torch.isfinite(torch.tensor(report.gradient_norm)))
        self.assertFalse(torch.equal(before, brain.next_obs_head.weight))

    def test_predictive_trainer_rejects_batches_without_valid_transitions(self) -> None:
        brain = QZ1CognitiveBrain(make_config())
        trainer = BrainPredictiveTrainer(brain)
        packet = SensoryPacket(
            obs=torch.randn(2, 3, 5),
            prev_action=torch.zeros(2, 3, 3),
            vitals=torch.randn(2, 3, 4),
        )
        before = brain.next_obs_head.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "no valid next-state transitions"):
            trainer.train_step(
                packet,
                valid_mask=torch.zeros(2, 3, dtype=torch.bool),
            )
        self.assertEqual(trainer.step_count, 0)
        self.assertTrue(torch.equal(before, brain.next_obs_head.weight))

    def test_two_speed_plasticity_api(self) -> None:
        brain = QZ1CognitiveBrain(make_config()).eval()
        hook = PlasticityHook(brain)
        obs = torch.randn(2, 1, 5)
        action = torch.randn(2, 1, 3)
        vitals = torch.randn(2, 1, 4)
        packet_0 = make_packet(obs, action, vitals)
        packet_1 = make_packet(
            torch.randn(2, 1, 5),
            torch.randn(2, 1, 3),
            torch.randn(2, 1, 4),
        )
        with torch.no_grad():
            first = brain(packet_0)
            second = brain(packet_1, memory_state=first.memory_state)
            full_packet = SensoryPacket(
                obs=torch.cat((obs, packet_1.obs), dim=1),
                prev_action=torch.cat((action, packet_1.prev_action), dim=1),
                vitals=torch.cat((vitals, packet_1.vitals), dim=1),
                alu_feedback=torch.cat(
                    (packet_0.alu_feedback, packet_1.alu_feedback), dim=1
                ),
            )
            full = brain(full_packet)
        self.assertTrue(torch.allclose(
            second.pred_next_obs[:, 0],
            full.pred_next_obs[:, 1],
            atol=1.0e-5,
            rtol=0.0,
        ))
        self.assertTrue(torch.allclose(
            second.pred_next_vit[:, 0],
            full.pred_next_vit[:, 1],
            atol=1.0e-5,
            rtol=0.0,
        ))

        parameters = [
            parameter
            for parameter in brain.parameters()
            if parameter.requires_grad
        ]
        count = 2
        for index in range(4):
            hook.record_transition(
                torch.randn(6),
                action=index % 3,
                reward=float(index % 2),
                value=0.1,
                next_value=0.2,
            )
        replay_batch = hook.sample_replay(
            count, generator=torch.Generator().manual_seed(7)
        )
        experience = {
            "log_probability_gradients": [
                torch.zeros(count, *parameter.shape)
                for parameter in parameters
            ],
            "scales": [1.0 for _ in parameters],
            "replay_batch": replay_batch,
        }
        anchor_packet = make_packet(
            torch.randn(2, 1, 5),
            torch.randn(2, 1, 3),
            torch.randn(2, 1, 4),
        )
        anchor = {
            "packet": anchor_packet,
            "next_obs": torch.randn(2, 1, 5),
            "next_vitals": torch.randn(2, 1, 4),
        }
        accepted = hook.consolidate_sleep(experience, anchor)
        self.assertTrue(accepted.accepted)
        self.assertLessEqual(accepted.anchor_loss_after, accepted.anchor_loss_before)

        snapshot = [parameter.detach().clone() for parameter in parameters]
        call_count = {"n": 0}

        def worsening_anchor() -> torch.Tensor:
            call_count["n"] += 1
            return torch.tensor(0.0 if call_count["n"] == 1 else 10.0)

        rejected = hook.consolidate_sleep(
            experience, worsening_anchor, rollback_attempts=2
        )
        self.assertFalse(rejected.accepted)
        for parameter, saved in zip(parameters, snapshot):
            self.assertTrue(torch.equal(parameter, saved))

    def test_optional_cognitive_modules_wire(self) -> None:
        config = make_config(
            enable_multi_pole=True,
            enable_neuromod=True,
            enable_topological=True,
            enable_contact_loop=True,
        )
        brain = QZ1CognitiveBrain(config).eval()
        packet = make_packet(
            torch.randn(1, 2, config.d_obs),
            torch.randn(1, 2, config.d_act),
            torch.randn(1, 2, config.d_vit),
        )
        with torch.no_grad():
            output = brain(packet)
        self.assertEqual(tuple(output.pred_next_obs.shape), (1, 2, config.d_obs))
        self.assertEqual(tuple(output.pred_next_vit.shape), (1, 2, config.d_vit))
        self.assertTrue(torch.isfinite(output.pred_next_obs).all())
        self.assertTrue(torch.isfinite(output.uncertainty).all())
        self.assertTrue(all(
            state is not None for state in output.memory_state["power_law_states"]
        ))
        self.assertIn("sheaf_energy", output.aux_losses)
        self.assertIn("bridge_energy", output.aux_losses)


if __name__ == "__main__":
    unittest.main()
