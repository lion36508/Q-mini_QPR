# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from qz1.conversation_tokenizer import (
    ByteConversationTokenizer,
    IGNORE_INDEX,
    ROLE_TOKEN_IDS,
    SPECIAL_TOKEN_IDS,
)


class ByteConversationTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteConversationTokenizer()

    def test_utf8_round_trip_including_non_ascii_text(self):
        source = "Hello! नमस्ते — কেমন আছো? 🙂"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(source)), source)

    def test_vocab_and_special_tokens_are_stable(self):
        self.assertEqual(self.tokenizer.vocab_size, 272)
        self.assertEqual(len(set(SPECIAL_TOKEN_IDS.values())), 16)
        self.assertEqual(ROLE_TOKEN_IDS["assistant"], 263)

    def test_assistant_only_labels_mask_user_text(self):
        encoded = self.tokenizer.encode_messages([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ])
        ids, labels = encoded["input_ids"], encoded["labels"]
        self.assertEqual(len(ids), len(labels))
        user_only_positions = [i for i, value in enumerate(ids) if value == ord("i")]
        self.assertTrue(user_only_positions)
        self.assertTrue(all(labels[i] == IGNORE_INDEX for i in user_only_positions))
        assistant_positions = [
            i for i, value in enumerate(ids) if value == ROLE_TOKEN_IDS["assistant"]
        ]
        self.assertEqual(len(assistant_positions), 1)
        self.assertEqual(labels[assistant_positions[0]], ROLE_TOKEN_IDS["assistant"])
        self.assertEqual(labels[-1], SPECIAL_TOKEN_IDS["eos"])

    def test_tokenizer_save_load_preserves_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            self.tokenizer.save(path)
            restored = ByteConversationTokenizer.load(path)
            self.assertEqual(restored.fingerprint, self.tokenizer.fingerprint)

    def test_prompt_omits_bos_when_reusing_live_conversation_memory(self):
        messages = [{"role": "user", "content": "Next turn"}]
        fresh = self.tokenizer.encode_prompt(messages)
        continued = self.tokenizer.encode_prompt(messages, add_bos=False)
        self.assertEqual(fresh[0], self.tokenizer.bos_token_id)
        self.assertEqual(continued[0], SPECIAL_TOKEN_IDS["message_start"])
        self.assertEqual(fresh[1:], continued)

    def test_invalid_roles_and_empty_conversations_rejected(self):
        with self.assertRaises(ValueError):
            self.tokenizer.encode_messages([])
        with self.assertRaises(ValueError):
            self.tokenizer.encode_messages([{"role": "system-admin", "content": "x"}])


if __name__ == "__main__":
    unittest.main()
