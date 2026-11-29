# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.conversation_tokenizer import ByteConversationTokenizer, SPECIAL_TOKEN_IDS
    from qz1.generation_40m import QZ1BrainMemoryGenerator
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1BrainMemoryGeneratorTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(814)
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=2,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            dropout=0.0,
            register_count=4,
            numeric_max_digits=8,
            power_law_poles=0,
            tie_embeddings=True,
        )
        return QZ1BrainMemory40M(config, enforce_40m_budget=False)

    def test_prompt_contains_fixed_assistant_prefix(self):
        tokenizer = ByteConversationTokenizer()
        prompt = tokenizer.encode_prompt([
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hi"},
        ])
        self.assertEqual(prompt[-2:], [
            SPECIAL_TOKEN_IDS["message_start"],
            SPECIAL_TOKEN_IDS["assistant"],
        ])
        self.assertGreater(len(prompt), 4)

    def test_generation_returns_versioned_memory_state(self):
        model = self.make_model()
        generator = QZ1BrainMemoryGenerator(model)
        result = generator.generate_reply(
            [{"role": "user", "content": "Hi"}],
            max_new_tokens=3,
            do_sample=False,
        )
        self.assertEqual(result.prompt_token_count, len(
            ByteConversationTokenizer().encode_prompt([
                {"role": "user", "content": "Hi"}
            ])
        ))
        self.assertGreater(len(result.generated_token_ids), 0)
        self.assertLessEqual(len(result.generated_token_ids), 3)
        self.assertTrue(all(
            token < 256 or token == SPECIAL_TOKEN_IDS["message_end"]
            for token in result.generated_token_ids
        ))
        self.assertIsInstance(result.text, str)
        self.assertEqual(result.memory_state.format, model.MEMORY_STATE_FORMAT)
        self.assertEqual(result.memory_state.batch_size, 1)
        self.assertEqual(len(result.memory_state.layer_states), 2)

    def test_memory_state_continues_without_replaying_bos(self):
        model = self.make_model()
        generator = QZ1BrainMemoryGenerator(model)
        first = generator.generate_reply(
            [{"role": "user", "content": "First turn"}],
            max_new_tokens=2,
            do_sample=False,
        )
        next_turn = generator.generate_reply(
            [{"role": "user", "content": "Second turn"}],
            memory_state=first.memory_state,
            max_new_tokens=2,
            do_sample=False,
        )
        fresh_length = len(ByteConversationTokenizer().encode_prompt([
            {"role": "user", "content": "Second turn"}
        ]))
        self.assertEqual(next_turn.prompt_token_count, fresh_length - 1)
        self.assertEqual(next_turn.memory_state.batch_size, 1)
        self.assertTrue(all(
            tensor is not None for tensor in next_turn.memory_state.layer_states
        ))

    def test_memory_state_round_trip_continues_without_replaying_bos(self):
        model = self.make_model()
        tokenizer = ByteConversationTokenizer()
        generator = QZ1BrainMemoryGenerator(model, tokenizer)
        first = generator.generate_reply(
            [{"role": "user", "content": "Hi"}],
            max_new_tokens=2,
            do_sample=False,
        )
        restored_state = type(first.memory_state).from_state_dict(
            first.memory_state.state_dict()
        )
        second_messages = [{"role": "user", "content": "Please continue."}]
        second = generator.generate_reply(
            second_messages,
            memory_state=restored_state,
            max_new_tokens=2,
            do_sample=False,
        )
        expected_prompt = tokenizer.encode_prompt(
            second_messages,
            add_bos=False,
        )
        self.assertEqual(second.prompt_token_count, len(expected_prompt))
        self.assertEqual(second.memory_state.format, model.MEMORY_STATE_FORMAT)
        self.assertTrue(all(
            state is not None for state in second.memory_state.layer_states
        ))

    def test_memory_state_rejects_wrong_format(self):
        model = self.make_model()
        generator = QZ1BrainMemoryGenerator(model)
        state = model.initial_memory_state(batch_size=1)
        from qz1.brain_memory_40m import QZ1BrainMemoryState
        bad_state = QZ1BrainMemoryState(
            format="old-format",
            batch_size=1,
            layer_states=state.layer_states,
        )
        with self.assertRaisesRegex(ValueError, "unsupported Brain\\+Memory"):
            generator.generate_reply(
                [{"role": "user", "content": "Hi"}],
                memory_state=bad_state,
                max_new_tokens=2,
            )


if __name__ == "__main__":
    unittest.main()
