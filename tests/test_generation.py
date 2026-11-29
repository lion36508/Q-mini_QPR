# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.cognitive import CognitiveAction
    from qz1.generation import GenerationConfig, QMiniLDLV4Generator, _sample_next_token
    from qz1.runtime import QMiniLDLV4Runtime
    from qz1.scratchpad import ALUInstruction, RegisterRef
    from qz1.v4 import QMiniLDLV4, QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class GenerationTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(901)
        return QMiniLDLV4(QMiniLDLV4Config(
            vocab_size=37, model_dim=16, num_layers=2, num_heads=2,
            key_dim=4, value_dim=5, ffn_multiplier=2.0, register_count=8,
        ))

    def test_greedy_generation_returns_continuable_memory_states(self):
        model = self.make_model()
        model.train()
        generator = QMiniLDLV4Generator(model)
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        result = generator.generate(
            prompt, GenerationConfig(max_new_tokens=4, do_sample=False)
        )
        self.assertEqual(tuple(result.sequences.shape), (1, 7))
        self.assertEqual(tuple(result.new_tokens.shape), (1, 4))
        self.assertEqual(len(result.states), 2)
        self.assertTrue(model.training)
        continuation = model(
            torch.tensor([[4]], dtype=torch.long),
            initial_states=result.states,
            return_states=True,
        )
        self.assertEqual(tuple(continuation.logits.shape), (1, 1, 37))

    def test_eos_stops_generation_and_finished_state_is_retained(self):
        model = self.make_model()
        generator = QMiniLDLV4Generator(model)
        model.core.lm_head = torch.nn.Linear(
            model.config.model_dim, model.config.vocab_size, bias=True
        )
        with torch.no_grad():
            model.core.lm_head.weight.zero_()
            model.core.lm_head.bias.fill_(-10)
            model.core.lm_head.bias[5] = 10
        result = generator.generate(
            torch.tensor([[1, 2]], dtype=torch.long),
            GenerationConfig(
                max_new_tokens=8, do_sample=False, eos_token_id=5, pad_token_id=0
            ),
        )
        self.assertEqual(tuple(result.new_tokens.shape), (1, 1))
        self.assertTrue(bool(result.finished.all()))

    def test_right_padded_prompts_match_independent_generation_and_states(self):
        model = self.make_model().eval()
        generator = QMiniLDLV4Generator(model)
        prompt = torch.tensor([
            [1, 2, 3, 0, 0],
            [4, 5, 6, 7, 8],
        ], dtype=torch.long)
        mask = torch.tensor([
            [True, True, True, False, False],
            [True, True, True, True, True],
        ])
        config = GenerationConfig(max_new_tokens=3, do_sample=False)
        batch_result = generator.generate(prompt, config, attention_mask=mask)
        single_result = generator.generate(prompt[:1, :3], config)
        torch.testing.assert_close(
            batch_result.new_tokens[:1], single_result.new_tokens,
            atol=0, rtol=0,
        )
        for batch_state, single_state in zip(batch_result.states, single_result.states):
            torch.testing.assert_close(
                batch_state[:1], single_state, atol=3e-6, rtol=3e-6
            )

    def test_top_k_ties_retain_exactly_k_tokens_with_stable_index_order(self):
        logits = torch.zeros((1, 9), dtype=torch.float32)
        config = GenerationConfig(
            max_new_tokens=1, do_sample=True, temperature=1.0,
            top_k=1, top_p=1.0,
        )
        torch.manual_seed(902)
        samples = torch.cat([
            _sample_next_token(logits, config) for _ in range(64)
        ], dim=0)
        self.assertTrue(torch.equal(samples, torch.zeros_like(samples)))

    def test_runtime_dispatch_executes_exact_alu_and_injects_result(self):
        model = self.make_model()
        runtime = QMiniLDLV4Runtime(register_count=8)
        runtime.scratchpad.execute(ALUInstruction("SET", 145, RegisterRef(0)))
        runtime.scratchpad.execute(ALUInstruction("SET", 27, RegisterRef(1)))
        with torch.no_grad():
            model.controller.action_head.weight.zero_()
            model.controller.action_head.bias.fill_(-20)
            model.controller.action_head.bias[int(CognitiveAction.CALL_ALU)] = 20

            model.controller.opcode_head.weight.zero_()
            model.controller.opcode_head.bias.fill_(-20)
            from qz1.scratchpad import ALU_OPCODES
            model.controller.opcode_head.bias[ALU_OPCODES.index("ADD")] = 20

            for head, target in (
                (model.controller.src1_head, 0),
                (model.controller.src2_head, 1),
                (model.controller.dst_head, 2),
            ):
                head.weight.zero_()
                head.bias.fill_(-20)
                head.bias[target] = 20

        generator = QMiniLDLV4Generator(model, runtime=runtime)
        result = generator.generate(
            torch.tensor([[1, 2]], dtype=torch.long),
            GenerationConfig(max_new_tokens=1, do_sample=False),
        )
        self.assertEqual(len(result.events), 1)
        event = result.events[0]
        self.assertEqual(event.decision.action, CognitiveAction.CALL_ALU)
        self.assertEqual(event.alu_result.value, 172)
        self.assertEqual(runtime.scratchpad.read(RegisterRef(2)), 172)
        self.assertTrue(all(bool(torch.isfinite(state).all()) for state in result.states))


    def test_power_law_generation_carries_extra_recurrent_states(self):
        model = QMiniLDLV4(QMiniLDLV4Config(
            vocab_size=37, model_dim=16, num_layers=2, num_heads=2,
            key_dim=4, value_dim=5, ffn_multiplier=2.0, register_count=8,
            power_law_poles=4,
        ))
        generator = QMiniLDLV4Generator(model)
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        result = generator.generate(
            prompt, GenerationConfig(max_new_tokens=3, do_sample=False)
        )
        self.assertEqual(len(result.states), 2)
        self.assertEqual(len(result.power_law_states), 2)
        self.assertEqual(tuple(result.power_law_states[0].shape), (1, 4, 2, 5, 4))
        next_output = model(
            torch.tensor([[4]], dtype=torch.long),
            initial_states=result.states,
            initial_power_law_states=result.power_law_states,
            return_states=True,
        )
        self.assertEqual(tuple(next_output.logits.shape), (1, 1, 37))
        self.assertEqual(len(next_output.power_law_states), 2)

    def test_power_law_runtime_injects_alu_result_into_both_memory_banks(self):
        model = QMiniLDLV4(QMiniLDLV4Config(
            vocab_size=37, model_dim=16, num_layers=1, num_heads=2,
            key_dim=4, value_dim=5, ffn_multiplier=2.0, register_count=8,
            power_law_poles=4,
        ))
        runtime = QMiniLDLV4Runtime(register_count=8)
        runtime.scratchpad.execute(ALUInstruction("SET", 145, RegisterRef(0)))
        runtime.scratchpad.execute(ALUInstruction("SET", 27, RegisterRef(1)))
        result = runtime.scratchpad.execute(
            ALUInstruction("ADD", RegisterRef(0), RegisterRef(2), RegisterRef(1))
        )
        injected = runtime.inject_alu_results(model, (result,))
        self.assertEqual(len(injected), 3)
        self.assertEqual(len(injected[1]), 1)
        self.assertEqual(len(injected[2]), 1)
        self.assertEqual(tuple(injected[2][0].shape), (1, 4, 2, 5, 4))

    def test_runtime_generation_requires_single_item_batch(self):
        generator = QMiniLDLV4Generator(self.make_model(), runtime=QMiniLDLV4Runtime())
        with self.assertRaises(ValueError):
            generator.generate(
                torch.tensor([[1, 2], [3, 4]]),
                GenerationConfig(max_new_tokens=1, do_sample=False),
            )

    def test_generation_sampling_arguments_are_validated(self):
        for kwargs in (
            {"temperature": 0.0},
            {"top_k": -1},
            {"top_p": 0.0},
            {"max_new_tokens": 0},
        ):
            with self.assertRaises(ValueError):
                GenerationConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
