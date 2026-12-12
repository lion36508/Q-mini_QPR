# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from qz1_v2.agent.tokenizer import ByteLevelTokenizer,SPECIAL_TO_ID


class ByteTokenizerTests(unittest.TestCase):
    def test_multilingual_utf8_roundtrip(self):
        tokenizer=ByteLevelTokenizer()
        text="Hello नमस्ते 🌱 — QZ1"
        ids=tokenizer.encode(text)
        self.assertTrue(all(0<=x<256 for x in ids))
        self.assertEqual(tokenizer.decode(ids),text)
        self.assertEqual(tokenizer.vocab_size,272)

    def test_message_roles_and_eos_boundaries(self):
        tokenizer=ByteLevelTokenizer()
        ids=tokenizer.encode_message("user","Hello")
        self.assertEqual(ids[0],SPECIAL_TO_ID["<bos>"])
        self.assertEqual(ids[1],SPECIAL_TO_ID["<user>"])
        self.assertEqual(ids[-1],SPECIAL_TO_ID["<eos>"])
        self.assertEqual(tokenizer.decode(ids),"Hello")

    def test_manifest_save_load_fingerprint(self):
        tokenizer=ByteLevelTokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"tokenizer.json"
            tokenizer.save(path)
            restored=ByteLevelTokenizer.load(path)
            self.assertEqual(restored.fingerprint,tokenizer.fingerprint)
            payload=path.read_text(encoding="utf-8").replace(tokenizer.fingerprint,"0"*64)
            path.write_text(payload,encoding="utf-8")
            with self.assertRaises(ValueError):
                ByteLevelTokenizer.load(path)

    def test_invalid_tokens_and_roles_rejected(self):
        tokenizer=ByteLevelTokenizer()
        with self.assertRaises(ValueError): tokenizer.decode([272])
        with self.assertRaises(ValueError): tokenizer.encode_message("unknown","x")


if __name__=="__main__": unittest.main()
