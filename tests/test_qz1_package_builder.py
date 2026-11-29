# SPDX-License-Identifier: Apache-2.0
import hashlib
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

if torch is not None:
    from scripts.build_qz1_40m_package import build_package
    from qz1.brain_memory_40m import MAXIMUM_PARAMETERS, MINIMUM_PARAMETERS
    from qz1.package_integrity import verify_package_integrity
    from qz1.generation_40m import load_qz1_model_from_package


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1PackageBuilderTests(unittest.TestCase):
    def test_builder_refuses_accidental_overwrite_and_replaces_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "QZ1-40M-Model"
            first_folder, first_archive, first_count = build_package(
                output, seed=101, overwrite=False
            )
            self.assertTrue(first_folder.is_dir())
            self.assertTrue(first_archive.is_file())

            with self.assertRaises(FileExistsError):
                build_package(output, seed=202, overwrite=False)

            second_folder, second_archive, second_count = build_package(
                output, seed=202, overwrite=True
            )
            self.assertEqual(second_folder, output)
            self.assertEqual(second_archive, output.parent / "QZ1-40M-Model.zip")
            self.assertEqual(second_count, first_count)
            self.assertEqual(
                json.loads((second_folder / "manifest.json").read_text())["seed"],
                202,
            )
            self.assertTrue(verify_package_integrity(second_folder)["status"] == "verified")
            self.assertFalse(list(Path(directory).glob(".QZ1-40M-Model.build-*")))

    def test_cpu_builder_writes_complete_untrained_model_package(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "QZ1-40M-Model"
            folder, archive, parameter_count = build_package(
                output, seed=9081, overwrite=False
            )

            self.assertTrue(folder.is_dir())
            self.assertTrue(archive.is_file())
            self.assertGreaterEqual(parameter_count, MINIMUM_PARAMETERS)
            self.assertLessEqual(parameter_count, MAXIMUM_PARAMETERS)

            required = (
                "initial_checkpoint.pt",
                "model_config.json",
                "tokenizer.json",
                "training_config.json",
                "manifest.json",
                "MODEL_CARD.md",
                "SHA256SUMS",
                "data/dataset_manifest.json",
                "source_snapshot/src/qz1/brain_memory_40m.py",
                "source_snapshot/scripts/train_qz1_40m_conversations.py",
                "source_snapshot/scripts/chat_qz1_40m.py",
                "source_snapshot/src/qz1/package_integrity.py",
            )
            for relative in required:
                with self.subTest(path=relative):
                    self.assertTrue((folder / relative).is_file())

            manifest = json.loads((folder / "manifest.json").read_text())
            self.assertEqual(manifest["package_status"], "initialized_not_trained")
            self.assertEqual(manifest["parameter_count"], parameter_count)
            self.assertEqual(manifest["dataset_count"], 0)
            self.assertFalse(manifest["components"]["environment"]["included"])

            dataset_manifest = json.loads(
                (folder / "data/dataset_manifest.json").read_text()
            )
            self.assertEqual(dataset_manifest["datasets"], [])
            self.assertEqual(dataset_manifest["status"], "no_training_corpus_supplied")

            checkpoint = torch.load(
                folder / "initial_checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertIs(checkpoint["trained"], False)
            self.assertEqual(checkpoint["global_step"], 0)
            self.assertEqual(checkpoint["parameter_count"], parameter_count)
            self.assertIsNone(checkpoint["optimizer_state"])
            self.assertEqual(
                checkpoint["tokenizer_fingerprint"],
                manifest["tokenizer_fingerprint"],
            )

            integrity = verify_package_integrity(folder)
            self.assertEqual(integrity["status"], "verified")
            self.assertEqual(integrity["parameter_count"], parameter_count)
            self.assertGreater(integrity["verified_payload_files"], 5)

            loaded_model, loaded_tokenizer, loaded_metadata = load_qz1_model_from_package(
                folder
            )
            self.assertFalse(loaded_metadata["trained"])
            self.assertFalse(loaded_metadata["validated"])
            self.assertEqual(
                loaded_model.session_fingerprint,
                loaded_metadata["session_fingerprint"],
            )
            expected_session_fingerprint = hashlib.sha256(
                (
                    hashlib.sha256(
                        (folder / "initial_checkpoint.pt").read_bytes()
                    ).hexdigest()
                    + ":"
                    + loaded_tokenizer.fingerprint
                ).encode("ascii")
            ).hexdigest()
            self.assertEqual(
                loaded_metadata["session_fingerprint"],
                expected_session_fingerprint,
            )
            state = loaded_model.initial_memory_state(batch_size=1)
            self.assertEqual(
                state.model_fingerprint,
                loaded_metadata["session_fingerprint"],
            )
            self.assertEqual(loaded_tokenizer.fingerprint, manifest["tokenizer_fingerprint"])

            checksum_lines = (folder / "SHA256SUMS").read_text(
                encoding="utf-8"
            ).splitlines()
            manifest_hash = hashlib.sha256(
                (folder / "manifest.json").read_bytes()
            ).hexdigest()
            self.assertIn(f"{manifest_hash}  manifest.json", checksum_lines)
            self.assertNotIn("data/dataset_manifest.json", manifest["file_sha256"])
            self.assertNotIn(
                "data/dataset_manifest.json",
                [line.split("  ", 1)[1] for line in checksum_lines],
            )

            # Adding approved corpus provenance later must not invalidate the
            # immutable build files, but the training entry point still checks
            # each dataset file against this mutable manifest.
            dataset_manifest["status"] = "approved"
            dataset_manifest["datasets"] = [{
                "file": "train.jsonl",
                "source": "https://example.invalid/dataset",
                "license": "CC-BY-4.0",
                "version": "test-v1",
                "split": "train",
                "sha256": "0" * 64,
            }]
            (folder / "data/dataset_manifest.json").write_text(
                json.dumps(dataset_manifest), encoding="utf-8"
            )
            self.assertEqual(
                verify_package_integrity(folder)["status"], "verified"
            )

            with (folder / "model_config.json").open("a", encoding="utf-8") as handle:
                handle.write(" ")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_package_integrity(folder)


if __name__ == "__main__":
    unittest.main()
