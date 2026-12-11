# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

try:
    from tokenizers import Tokenizer as _Tokenizer  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name != "tokenizers":
        raise
    TOKENIZERS_AVAILABLE = False
else:
    TOKENIZERS_AVAILABLE = True

from qz1.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    QMiniLDLTokenizer,
)


@unittest.skipUnless(TOKENIZERS_AVAILABLE, "install optional tokenizers extra")
class QMiniLDLTokenizerTests(unittest.TestCase):
    def train_tokenizer(self):
        tokenizer = QMiniLDLTokenizer(vocab_size=512, min_frequency=1)
        corpus = [
            "Q-Mini-LDL recurrent memory; exact ALU: 145 + 27 = 172.",
            "অসমীয়া ভাষা আৰু গণিতৰ সঠিক গণনা।",
            "हिंदी में तर्क, गणित और प्रोग्रामिंग।",
            "English text with punctuation, tabs\\tand newlines\\n.",
            "print((145 + 27) % 7) # deterministic calculator trace",
        ] * 10
        tokenizer.train_from_iterator(iter(corpus), length=len(corpus))
        return tokenizer

    def test_multilingual_bytelevel_roundtrip_and_special_tokens(self):
        tokenizer = self.train_tokenizer()
        text = "অসমীয়া + हिंदी + English — 145/27"
        ids = tokenizer.encode(text)
        self.assertEqual(ids[0], tokenizer.bos_token_id)
        self.assertEqual(ids[-1], tokenizer.eos_token_id)
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertGreaterEqual(tokenizer.vocab_size, 260)
        self.assertEqual(set(tokenizer.special_token_ids), {
            PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, "<|unk|>"
        })

    def test_save_load_preserves_fingerprint_and_behavior(self):
        tokenizer = self.train_tokenizer()
        text = "exact fractions: -172/45 and zero = 0"
        expected = tokenizer.encode(text)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            digest = tokenizer.save(path)
            loaded = QMiniLDLTokenizer.load(path)
            self.assertEqual(digest, tokenizer.fingerprint)
            self.assertEqual(loaded.fingerprint, tokenizer.fingerprint)
            self.assertEqual(loaded.encode(text), expected)
            self.assertEqual(loaded.decode(expected), text)

    def test_vocab_size_mismatch_is_explicit(self):
        tokenizer = self.train_tokenizer()
        with self.assertRaises(ValueError):
            tokenizer.assert_vocab_size(tokenizer.vocab_size + 1)

    def test_invalid_training_data_and_encode_inputs_rejected(self):
        tokenizer = QMiniLDLTokenizer(vocab_size=300)
        with self.assertRaises(ValueError):
            tokenizer.train_from_iterator(iter(()))
        with self.assertRaises(TypeError):
            tokenizer.train_from_iterator(iter(["valid", 123]))
        with self.assertRaises(TypeError):
            tokenizer.encode(123)

    def test_minimum_vocab_size_guard(self):
        with self.assertRaises(ValueError):
            QMiniLDLTokenizer(vocab_size=259)


if __name__ == "__main__":
    unittest.main()
