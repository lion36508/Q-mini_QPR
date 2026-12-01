# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

from qz1.conversation_tokenizer import IGNORE_INDEX, ByteConversationTokenizer

if torch is not None:
    from qz1_training.conversation_data import collate_conversations, iter_conversation_jsonl


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class ConversationDataTests(unittest.TestCase):
    def test_jsonl_reader_accepts_explicit_conversation_records(self):
        tokenizer = ByteConversationTokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            record = {"messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]}
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            rows = list(iter_conversation_jsonl(path, tokenizer))
        self.assertEqual(len(rows), 1)
        self.assertIn("input_ids", rows[0])
        self.assertIn("labels", rows[0])

    def test_jsonl_reader_enforces_token_limit_without_truncation(self):
        tokenizer = ByteConversationTokenizer()
        record = {"messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]}
        expected = tokenizer.encode_messages(record["messages"])
        token_count = len(expected["input_ids"])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bounded.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            exact = list(iter_conversation_jsonl(
                path, tokenizer, max_conversation_tokens=token_count
            ))
            self.assertEqual(exact, [expected])

            with self.assertRaisesRegex(ValueError, "Split at complete message/turn boundaries"):
                list(iter_conversation_jsonl(
                    path, tokenizer, max_conversation_tokens=token_count - 1
                ))

            # None is an explicit opt-out; the default remains bounded.
            unbounded = list(iter_conversation_jsonl(
                path, tokenizer, max_conversation_tokens=None
            ))
            self.assertEqual(unbounded, [expected])

    def test_jsonl_reader_rejects_boolean_token_limit(self):
        tokenizer = ByteConversationTokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer >= 2"):
                list(iter_conversation_jsonl(
                    path, tokenizer, max_conversation_tokens=True
                ))

    def test_collator_masks_padding_and_preserves_ignore_labels(self):
        rows = [
            {"input_ids": [257, 259, 263, 72], "labels": [-100, -100, 263, 72]},
            {"input_ids": [257, 259, 262, 72, 260], "labels": [-100, -100, -100, -100, -100]},
        ]
        batch = collate_conversations(rows)
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 5))
        self.assertTrue(bool(batch["attention_mask"][0, :4].all()))
        self.assertFalse(bool(batch["attention_mask"][0, 4]))
        self.assertEqual(int(batch["labels"][0, 4]), IGNORE_INDEX)
        self.assertEqual(int(batch["input_ids"][0, 4]), 256)


if __name__ == "__main__":
    unittest.main()
