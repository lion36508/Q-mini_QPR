# SPDX-License-Identifier: Apache-2.0
"""Conversation tests for the complete QZ1 Advanced Brain runtime."""
from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from qz1.advanced_brain_40m import (
        QZ1AdvancedBrain40M,
        QZ1AdvancedMemoryState,
    )
    from qz1.advanced_generation_40m import QZ1AdvancedBrainGenerator
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.conversation_tokenizer import ByteConversationTokenizer
    from qz1.v4 import QMiniLDLV4Config


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1AdvancedGenerationTests(unittest.TestCase):
    def small_model(self):
        config = QMiniLDLV4Config(
            vocab_size=272,
            model_dim=32,
            num_layers=1,
            num_heads=2,
            key_dim=8,
            value_dim=8,
            ffn_multiplier=2.0,
            register_count=4,
            numeric_max_digits=8,
            power_law_poles=0,
            tie_embeddings=True,
        )
        base = QZ1BrainMemory40M(config, enforce_40m_budget=False)
        base.session_fingerprint = "a" * 64
        return QZ1AdvancedBrain40M(
            base,
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )

    def test_chat_generates_and_carries_full_advanced_memory(self):
        model = self.small_model()
        tokenizer = ByteConversationTokenizer()
        chat = QZ1AdvancedBrainGenerator(model, tokenizer)
        first = chat.generate_reply(
            [{"role": "user", "content": "Hi"}],
            max_new_tokens=4,
            do_sample=False,
        )
        self.assertGreaterEqual(len(first.generated_token_ids), 1)
        self.assertLessEqual(len(first.generated_token_ids), 4)
        self.assertTrue(torch.isfinite(first.memory_state.byte_tail.float()).all())
        self.assertEqual(first.memory_state.base_state.model_fingerprint, "a" * 64)
        self.assertGreater(first.memory_state.step, 0)

        snapshot = first.memory_state.state_dict()
        restored = QZ1AdvancedMemoryState.from_state_dict(snapshot)
        torch.testing.assert_close(restored.byte_tail, first.memory_state.byte_tail)
        torch.testing.assert_close(
            restored.hopfield_state.keys, first.memory_state.hopfield_state.keys
        )
        second = chat.generate_reply(
            [{"role": "user", "content": "Tell me one fact."}],
            memory_state=restored,
            max_new_tokens=3,
            do_sample=False,
        )
        self.assertGreater(second.memory_state.step, restored.step)
        self.assertEqual(
            second.prompt_token_count,
            len(tokenizer.encode_prompt(
                [{"role": "user", "content": "Tell me one fact."}],
                add_bos=False,
            )),
        )

    def test_generator_rejects_memory_from_a_different_checkpoint(self):
        model = self.small_model()
        chat = QZ1AdvancedBrainGenerator(model, ByteConversationTokenizer())
        foreign_base = QZ1BrainMemory40M(
            model.base.config, enforce_40m_budget=False
        )
        foreign_base.session_fingerprint = "b" * 64
        foreign_model = QZ1AdvancedBrain40M(
            foreign_base,
            sparse_banks=4,
            active_banks=2,
            powerlaw_poles=2,
            hopfield_capacity=8,
            latent_steps=3,
        )
        foreign_state = foreign_model.initial_memory_state(1, device="cpu")
        with self.assertRaisesRegex(ValueError, "different model checkpoint"):
            chat.generate_reply(
                [{"role": "user", "content": "Hello"}],
                memory_state=foreign_state,
                max_new_tokens=2,
            )

    def test_advanced_session_snapshot_rejects_unknown_schema(self):
        model = self.small_model()
        state = model.initial_memory_state(1, device="cpu")
        payload = state.state_dict()
        payload["unknown"] = True
        with self.assertRaises(ValueError):
            QZ1AdvancedMemoryState.from_state_dict(payload)


if __name__ == "__main__":
    unittest.main()
