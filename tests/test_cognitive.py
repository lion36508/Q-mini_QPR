# SPDX-License-Identifier: Apache-2.0
import unittest
from fractions import Fraction

from qz1.agenda import AgendaItem, EpistemicAgenda

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.cognitive import (
        CognitiveAction,
        CognitiveControlOutput,
        EpistemicHaltController,
        QMiniLDLCognitiveController,
        decode_control_decision,
    )
    from qz1.cognitive_training import CognitiveTargets
    from qz1.runtime import QMiniLDLV4Runtime
    from qz1.scratchpad import ALU_OPCODES, ALUInstruction, RegisterRef
    from qz1.v4 import QMiniLDLV4, QMiniLDLV4Config


class AgendaTests(unittest.TestCase):
    def test_agenda_picks_highest_salience_and_preserves_fifo_ties(self):
        agenda = EpistemicAgenda()
        agenda.add(AgendaItem("first", "first", 0.5))
        agenda.add(AgendaItem("second", "second", 0.5))
        agenda.add(AgendaItem("urgent", "urgent", 0.1, contradiction=1.0))
        self.assertEqual(agenda.pop().item.item_id, "urgent")
        self.assertEqual(agenda.pop().item.item_id, "first")
        self.assertEqual(agenda.pop().item.item_id, "second")
        self.assertIsNone(agenda.pop())

    def test_agenda_rejects_invalid_scores(self):
        with self.assertRaises(ValueError):
            AgendaItem("bad", "prompt", float("nan"))
        with self.assertRaises(ValueError):
            EpistemicAgenda(uncertainty_weight=0.5, contradiction_weight=0.5,
                            information_gain_weight=0.5)


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class CognitiveControllerTests(unittest.TestCase):
    def test_controller_shapes_and_output_ranges(self):
        torch.manual_seed(51)
        controller = QMiniLDLCognitiveController(model_dim=16, register_count=8)
        output = controller(torch.randn(2, 5, 16))
        self.assertEqual(tuple(output.action_logits.shape), (2, 5, 3))
        self.assertEqual(tuple(output.opcode_logits.shape), (2, 5, len(ALU_OPCODES)))
        self.assertEqual(tuple(output.src1_logits.shape), (2, 5, 8))
        self.assertTrue(bool(((output.uncertainty >= 0) & (output.uncertainty <= 1)).all()))
        self.assertTrue(bool((output.residual >= 0).all()))

    def test_call_alu_decodes_to_typed_register_instruction(self):
        def logits(size, selected):
            result = torch.full((1, 1, size), -10.0)
            result[0, 0, selected] = 10.0
            return result

        add_index = ALU_OPCODES.index("ADD")
        output = CognitiveControlOutput(
            action_logits=logits(3, int(CognitiveAction.CALL_ALU)),
            uncertainty=torch.tensor([[0.2]]),
            residual=torch.tensor([[0.1]]),
            opcode_logits=logits(len(ALU_OPCODES), add_index),
            src1_logits=logits(8, 0),
            src2_logits=logits(8, 1),
            dst_logits=logits(8, 2),
        )
        decision = decode_control_decision(output)
        self.assertEqual(decision.action, CognitiveAction.CALL_ALU)
        self.assertEqual(decision.instruction, ALUInstruction(
            "ADD", RegisterRef(0), RegisterRef(2), RegisterRef(1)
        ))

        runtime = QMiniLDLV4Runtime(register_count=8)
        runtime.scratchpad.execute(ALUInstruction("SET", 145, RegisterRef(0)))
        runtime.scratchpad.execute(ALUInstruction("SET", 27, RegisterRef(1)))
        result = runtime.decode_and_dispatch(output)
        self.assertEqual(result.alu_result.value, 172)
        self.assertEqual(runtime.scratchpad.read(RegisterRef(2)), 172)

    def test_low_confidence_controller_fails_closed_to_think(self):
        output = CognitiveControlOutput(
            action_logits=torch.zeros(1, 1, 3),
            uncertainty=torch.tensor([[0.4]]),
            residual=torch.tensor([[0.5]]),
            opcode_logits=torch.zeros(1, 1, len(ALU_OPCODES)),
            src1_logits=torch.zeros(1, 1, 8),
            src2_logits=torch.zeros(1, 1, 8),
            dst_logits=torch.zeros(1, 1, 8),
        )
        decision = decode_control_decision(output)
        self.assertEqual(decision.action, CognitiveAction.THINK)
        self.assertIsNone(decision.instruction)

    def test_two_step_hysteresis_and_reset_on_instability(self):
        halter = EpistemicHaltController(
            uncertainty_threshold=0.1, residual_threshold=0.05,
            patience=2, min_steps=1, max_steps=5,
        )
        first = halter.observe(0.05, 0.01)
        self.assertFalse(first.halt)
        self.assertEqual(first.stable_steps, 1)
        unstable = halter.observe(0.4, 0.01)
        self.assertFalse(unstable.halt)
        self.assertEqual(unstable.stable_steps, 0)
        self.assertFalse(halter.observe(0.05, 0.01).halt)
        converged = halter.observe(0.05, 0.01)
        self.assertTrue(converged.halt)
        self.assertFalse(converged.forced)
        with self.assertRaises(RuntimeError):
            halter.observe(0.05, 0.01)
        halter.reset()
        self.assertEqual(halter.observe(0.05, 0.01).step, 1)

    def test_halting_has_hard_maximum(self):
        halter = EpistemicHaltController(
            uncertainty_threshold=0.01, residual_threshold=0.01,
            patience=3, min_steps=1, max_steps=2,
        )
        self.assertFalse(halter.observe(0.9, 0.9).halt)
        decision = halter.observe(0.9, 0.9)
        self.assertTrue(decision.halt)
        self.assertTrue(decision.forced)


    def test_regression_masks_ignore_missing_nan_labels(self):
        from qz1.cognitive_training import compute_cognitive_loss

        controller = QMiniLDLCognitiveController(model_dim=8, register_count=4)
        output = controller(torch.randn(1, 3, 8))
        targets = CognitiveTargets(
            actions=torch.tensor([[0, 1, 2]], dtype=torch.long),
            uncertainty=torch.tensor([[0.4, float("nan"), 0.2]]),
            uncertainty_mask=torch.tensor([[True, False, True]], dtype=torch.bool),
            residual=torch.tensor([[0.5, float("nan"), 0.1]]),
            residual_mask=torch.tensor([[True, False, True]], dtype=torch.bool),
        )
        losses = compute_cognitive_loss(output, targets)
        self.assertTrue(torch.isfinite(losses.uncertainty))
        self.assertTrue(torch.isfinite(losses.residual))
        losses.total.backward()
        self.assertTrue(torch.isfinite(controller.uncertainty_head.weight.grad).all())

    def test_regression_mask_requires_boolean_shape_and_targets(self):
        from qz1.cognitive_training import compute_cognitive_loss

        controller = QMiniLDLCognitiveController(model_dim=8, register_count=4)
        output = controller(torch.randn(1, 2, 8))
        targets = CognitiveTargets(
            actions=torch.tensor([[0, 2]], dtype=torch.long),
            uncertainty=torch.tensor([[0.2, 0.3]]),
            uncertainty_mask=torch.tensor([[1, 0]], dtype=torch.long),
        )
        with self.assertRaises(TypeError):
            compute_cognitive_loss(output, targets)

    def test_v4_small_model_joint_loss_trains_controller_and_core(self):
        torch.manual_seed(52)
        config = QMiniLDLV4Config(
            vocab_size=37, model_dim=16, num_layers=2, num_heads=2,
            key_dim=4, value_dim=5, ffn_multiplier=2.0, register_count=8,
        )
        model = QMiniLDLV4(config)
        tokens = torch.randint(0, 37, (2, 6))
        actions = torch.full((2, 6), int(CognitiveAction.THINK), dtype=torch.long)
        actions[:, 2] = int(CognitiveAction.CALL_ALU)
        opcode_targets = torch.full((2, 6), -100, dtype=torch.long)
        opcode_targets[:, 2] = ALU_OPCODES.index("ADD")
        output = model(
            tokens,
            labels=tokens,
            return_states=True,
            cognitive_targets=CognitiveTargets(
                actions=actions,
                opcodes=opcode_targets,
                src1=torch.zeros((2, 6), dtype=torch.long),
                src2=torch.ones((2, 6), dtype=torch.long),
                dst=torch.full((2, 6), 2, dtype=torch.long),
                uncertainty=torch.full((2, 6), 0.3),
                residual=torch.full((2, 6), 0.1),
            ),
        )
        self.assertEqual(tuple(output.logits.shape), (2, 6, 37))
        self.assertEqual(tuple(output.control.action_logits.shape), (2, 6, 3))
        self.assertEqual(len(output.states), 2)
        self.assertIsNotNone(output.cognitive_loss)
        self.assertIsNotNone(output.joint_loss)
        output.joint_loss.backward()
        self.assertTrue(torch.isfinite(model.controller.action_head.weight.grad).all())
        self.assertTrue(torch.isfinite(model.controller.opcode_head.weight.grad).all())
        self.assertTrue(torch.isfinite(model.core.blocks[0].memory.rotation_weight.grad).all())


    def test_exact_alu_result_is_encoded_and_injected_into_all_layer_memories(self):
        config = QMiniLDLV4Config(
            vocab_size=37, model_dim=16, num_layers=2, num_heads=2,
            key_dim=4, value_dim=5, ffn_multiplier=2.0, register_count=8,
        )
        model = QMiniLDLV4(config)
        runtime = QMiniLDLV4Runtime(register_count=8)
        runtime.scratchpad.execute(ALUInstruction("SET", 145, RegisterRef(0)))
        runtime.scratchpad.execute(ALUInstruction("SET", 27, RegisterRef(1)))
        result = runtime.scratchpad.execute(
            ALUInstruction("ADD", RegisterRef(0), RegisterRef(2), RegisterRef(1))
        )
        encoded_hidden, injected_states = runtime.inject_alu_results(model, (result,))
        self.assertEqual(tuple(encoded_hidden.shape), (1, 16))
        self.assertEqual(len(injected_states), 2)
        for state in injected_states:
            self.assertTrue(bool(torch.isfinite(state).all()))
        self.assertEqual(runtime.scratchpad.read(RegisterRef(2)), 172)

        next_tokens = torch.randint(0, 37, (1, 3))
        continuation = model(next_tokens, initial_states=injected_states, return_states=True)
        self.assertEqual(tuple(continuation.logits.shape), (1, 3, 37))


    def test_nano_config_accepts_the_trained_tokenizer_vocabulary(self):
        config = QMiniLDLV4Config.nano_10m(vocab_size=512)
        self.assertEqual(config.vocab_size, 512)

    def test_nano_10m_configuration_has_exact_instantiated_parameter_count(self):
        model = QMiniLDLV4(QMiniLDLV4Config.nano_10m())
        self.assertEqual(model.parameter_count(), 9_995_572)
        self.assertEqual(model.config.register_count, 32)
        self.assertEqual(model.opcode_count, 19)


if __name__ == "__main__":
    unittest.main()
