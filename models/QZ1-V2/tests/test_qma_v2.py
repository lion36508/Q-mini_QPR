# SPDX-License-Identifier: Apache-2.0
import json
import struct
import tempfile
import unittest
from pathlib import Path

import torch

from qz1_v2.qma_v2 import (
    QMA6_FORMAT, QMA6_MAGIC, load_qma_v2, save_qma_v2,
)


class QMA6ContainerTests(unittest.TestCase):
    def test_csd_q5_fp16scale_q5_and_full_fp16_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.qma"
            torch.manual_seed(701)
            state = {
                "embedding": torch.randn(32, 17, dtype=torch.float32),
                "projection": torch.randn(7, 9, dtype=torch.float32),
                "norm": torch.randn(13, dtype=torch.float32),
                "full_precision": torch.randn(3, 5, dtype=torch.float32),
            }
            report = save_qma_v2(
                path, state, {"model_dim": 128},
                metadata={
                    "tensor_kinds": {
                        "projection": "q5_g64_fp16",
                        "full_precision": "fp16",
                    },
                    "note": "QZ1 V2 test fixture",
                },
                tokenizer_bytes=b"QZ1-V2-tokenizer",
            )
            self.assertEqual(path.read_bytes()[:4], QMA6_MAGIC)
            config, loaded, tokenizer = load_qma_v2(path)
            self.assertEqual(config, {"model_dim": 128})
            self.assertEqual(tokenizer, b"QZ1-V2-tokenizer")
            self.assertEqual(set(loaded), set(state))
            self.assertEqual(loaded["full_precision"].dtype, torch.float16)
            self.assertEqual(loaded["embedding"].dtype, torch.float32)
            self.assertEqual(report["format"], QMA6_FORMAT)
            self.assertEqual(report["parameter_count"], sum(x.numel() for x in state.values()))
            self.assertTrue(torch.isfinite(loaded["embedding"]).all())
            self.assertGreater(report["bits_per_parameter_including_all_overhead"], 0.0)

    def test_q5_payload_is_deterministic_and_rows_crop_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q5.qma"
            weights = torch.tensor(
                [[-1.0, -0.2, 0.0, 0.2, 1.0, 2.0, -2.0, 0.5, 0.25]],
                dtype=torch.float32,
            )
            first = save_qma_v2(path, {"w": weights}, {}, tokenizer_bytes=b"")
            _, loaded, _ = load_qma_v2(path)
            second = save_qma_v2(path, {"w": weights}, {}, tokenizer_bytes=b"")
            self.assertEqual(first["sha256"], second["sha256"])
            self.assertEqual(tuple(loaded["w"].shape), tuple(weights.shape))
            self.assertFalse(torch.equal(loaded["w"], weights))

    def test_fp16_only_archive_is_lossless_after_fp16_cast(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fp16.qma"
            weights = torch.randn(3, 7, dtype=torch.float32)
            save_qma_v2(path, {"w": weights}, {}, metadata={
                "tensor_kinds": {"w": "fp16"}
            })
            _, loaded, _ = load_qma_v2(path)
            torch.testing.assert_close(loaded["w"], weights.to(torch.float16))

    def test_crc32_mismatch_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "crc.qma"
            save_qma_v2(path, {"w": torch.randn(16)}, {})
            raw = bytearray(path.read_bytes())
            header_len = struct.unpack_from("<I", raw, 4)[0]
            crc_offset = 8 + header_len
            raw[crc_offset] ^= 0x01
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "CRC32 checksum mismatch"):
                load_qma_v2(path)

    def test_bad_magic_unknown_kind_truncation_and_header_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.qma"
            save_qma_v2(path, {"w": torch.randn(4)}, {})
            raw = bytearray(path.read_bytes())
            raw[:4] = b"NOPE"
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "magic"):
                load_qma_v2(path)

            save_qma_v2(path, {"w": torch.randn(4)}, {})
            raw = bytearray(path.read_bytes())
            header_len = struct.unpack_from("<I", raw, 4)[0]
            header = json.loads(raw[8:8 + header_len])
            header["tensors"][0]["kind"] = "unsupported"
            header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
            crc = raw[8 + header_len:12 + header_len]
            body = raw[12 + header_len:]
            path.write_bytes(
                QMA6_MAGIC + struct.pack("<I", len(header_bytes))
                + header_bytes + crc + body
            )
            with self.assertRaisesRegex(ValueError, "unsupported QMA6 tensor kind"):
                load_qma_v2(path)

            save_qma_v2(path, {"w": torch.randn(4)}, {})
            path.write_bytes(path.read_bytes()[:-2])
            with self.assertRaises(ValueError):
                load_qma_v2(path)

    def test_duplicate_json_keys_and_caller_size_limit_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.qma"
            header = b'{"format":"bad","format":"bad2"}'
            path.write_bytes(
                QMA6_MAGIC + struct.pack("<I", len(header)) + header
                + b"\x00\x00\x00\x00"
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_qma_v2(path)

            save_qma_v2(path, {"w": torch.ones(4)}, {})
            with self.assertRaisesRegex(ValueError, "caller-provided limit"):
                load_qma_v2(path, max_uncompressed_bytes=1)

    def test_invalid_tensors_and_tensor_kind_overrides_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.qma"
            with self.assertRaises(TypeError):
                save_qma_v2(path, {"i": torch.tensor([1, 2])}, {})
            with self.assertRaises(ValueError):
                save_qma_v2(path, {"w": torch.ones(2)}, {}, metadata={
                    "tensor_kinds": {"w": "unknown-kind"}
                })
            with self.assertRaises(ValueError):
                save_qma_v2(path, {"w": torch.tensor([float("nan")])}, {})


if __name__ == "__main__":
    unittest.main()
