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
    from scripts.init_qz1_40m_training_workspace import initialize_workspace
    from qz1_training.checkpoints import export_model_weights
    from qz1_training.inference import load_trained_qz1_model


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
                "manifest.json",
                "MODEL_CARD.md",
                "SOURCE_BUNDLE.md",
                "SHA256SUMS",
                "source_snapshot/src/qz1/brain_memory_40m.py",
                "source_snapshot/src/qz1/package_integrity.py",
            )
            for relative in required:
                with self.subTest(path=relative):
                    self.assertTrue((folder / relative).is_file())

            manifest = json.loads((folder / "manifest.json").read_text())
            model_config = json.loads((folder / "model_config.json").read_text())
            self.assertEqual(model_config["build_device"], "cpu")
            self.assertEqual(model_config["initial_weight_dtype"], "float32")
            self.assertEqual(manifest["build_device"], "cpu")
            self.assertEqual(manifest["initial_weight_dtype"], "float32")
            self.assertEqual(manifest["package_status"], "initialized_not_trained")
            self.assertEqual(manifest["parameter_count"], parameter_count)
            self.assertFalse(manifest["components"]["environment"]["included"])

            self.assertFalse((folder / "training_config.json").exists())
            self.assertFalse((folder / "data").exists())
            source_root = folder / "source_snapshot"
            for relative in (
                "src/qz1/advanced_brain_40m.py",
                "src/qz1/advanced_generation_40m.py",
                "src/qz1/brain_memory_40m.py",
                "src/qz1/training.py",
                "src/qz1_training/conversation_training.py",
                "src/qz1_training/workspace.py",
                "src/qz1_training/checkpoints.py",
                "scripts/build_qz1_40m_package.py",
                "scripts/upgrade_qz1_40m_advanced_package.py",
                "scripts/run_qz1_advanced_language_pipeline.py",
                "scripts/train_qz1_advanced_language.py",
                "scripts/import_tinystories_english.py",
                "docs/QZ1_ADVANCED_FRESH_COLAB.md",
                "README.md",
                "LICENSE",
                "pyproject.toml",
            ):
                with self.subTest(source=relative):
                    self.assertTrue((source_root / relative).is_file())
            self.assertFalse((source_root / "tests").exists())
            self.assertFalse((source_root / "src" / "qmini").exists())
            self.assertFalse((source_root / "src" / "qz1_simulation").exists())
            self.assertFalse(manifest["training_system"]["included"])
            self.assertTrue(manifest["training_system"]["source_code_included"])
            self.assertEqual(manifest["training_system"]["framework"], "PyTorch")
            self.assertTrue(manifest["source_bundle"]["includes_training_code"])
            self.assertFalse(manifest["source_bundle"]["includes_datasets"])
            self.assertFalse(manifest["source_bundle"]["includes_optimizer_state"])
            self.assertFalse(manifest["source_bundle"]["includes_training_checkpoints"])
            self.assertFalse(manifest["source_bundle"]["includes_environment_or_simulator"])
            self.assertFalse(manifest["source_bundle"]["includes_tests"])
            source_guide = (folder / "SOURCE_BUNDLE.md").read_text(encoding="utf-8")
            self.assertIn("source_snapshot/src/qz1_training/", source_guide)
            self.assertIn("initialized FP32 weights, not trained weights", source_guide)

            checkpoint = torch.load(
                folder / "initial_checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(
                checkpoint["format"], "qz1-brain-memory-initial-weights-v1"
            )
            self.assertEqual(checkpoint["parameter_count"], parameter_count)
            self.assertTrue(all(
                tensor.device.type == "cpu" and tensor.dtype == torch.float32
                for tensor in checkpoint["model_state"].values()
                if tensor.is_floating_point()
            ))
            for training_key in (
                "trained", "global_step", "dataset_fingerprint",
                "optimizer_state", "scheduler_state", "data_cursor",
            ):
                self.assertNotIn(training_key, checkpoint)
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

            # Training artifacts live in a separate workspace. Only a
            # weights-only export crosses back into model inference.
            training_dir = initialize_workspace(
                output.parent / "QZ1-40M-Training",
                model_package=folder,
            )
            latest_weights = (
                training_dir / "checkpoints" / "latest_model_weights.pt"
            )
            weights_digest = export_model_weights(
                loaded_model,
                latest_weights,
                step=1,
                tokenizer_fingerprint=loaded_tokenizer.fingerprint,
            )
            training_status = {
                "format": "qz1-training-status-v1",
                "status": "training_in_progress",
                "model_package_manifest_sha256": hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest(),
                "tokenizer_fingerprint": loaded_tokenizer.fingerprint,
                "device": "cpu",
                "precision": "float32",
                "latest_model_weights": "checkpoints/latest_model_weights.pt",
                "latest_model_weights_sha256": weights_digest,
                "latest_model_weights_step": 1,
            }
            (training_dir / "training_status.json").write_text(
                json.dumps(training_status), encoding="utf-8"
            )
            resumed_model, resumed_tokenizer, resumed_metadata = (
                load_trained_qz1_model(folder, training_dir)
            )
            self.assertTrue(resumed_metadata["trained"])
            self.assertFalse(resumed_metadata["validated"])
            self.assertEqual(resumed_metadata["weights_kind"], "latest")
            self.assertEqual(resumed_metadata["step"], 1)
            self.assertEqual(
                resumed_tokenizer.fingerprint, loaded_tokenizer.fingerprint
            )
            self.assertEqual(
                resumed_model.session_fingerprint,
                resumed_metadata["session_fingerprint"],
            )

            # A tampered export must never be accepted by the inference loader.
            training_status["latest_model_weights_sha256"] = "0" * 64
            (training_dir / "training_status.json").write_text(
                json.dumps(training_status), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_trained_qz1_model(folder, training_dir)

            checksum_lines = (folder / "SHA256SUMS").read_text(
                encoding="utf-8"
            ).splitlines()
            manifest_hash = hashlib.sha256(
                (folder / "manifest.json").read_bytes()
            ).hexdigest()
            self.assertIn(f"{manifest_hash}  manifest.json", checksum_lines)
            # The manifest excludes its own hash to avoid a recursive
            # digest; the separate release checksum file includes it.
            self.assertNotIn("manifest.json", manifest["file_sha256"])
            self.assertIn(
                "manifest.json",
                [line.split("  ", 1)[1] for line in checksum_lines],
            )

            unexpected_training_file = folder / "training_status.json"
            unexpected_training_file.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training assets must remain outside"):
                verify_package_integrity(folder)
            unexpected_training_file.unlink()

            untracked_file = folder / "extra.txt"
            untracked_file.write_text("not in manifest", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "untracked files"):
                verify_package_integrity(folder)
            untracked_file.unlink()

            with (folder / "model_config.json").open("a", encoding="utf-8") as handle:
                handle.write(" ")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_package_integrity(folder)


if __name__ == "__main__":
    unittest.main()
