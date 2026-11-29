# SPDX-License-Identifier: Apache-2.0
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
    from scripts.chat_qz1_40m import resolve_session_state_path


@unittest.skipIf(torch is None, "optional PyTorch extra is not installed")
class QZ1ChatSessionPathTests(unittest.TestCase):
    def test_session_state_must_be_outside_model_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "QZ1-40M-Model"
            package.mkdir()
            training = root / "QZ1-Training"
            training.mkdir()
            outside = resolve_session_state_path(
                package, training, root / "QZ1-user-session.pt"
            )
            self.assertEqual(outside, root / "QZ1-user-session.pt")

            with self.assertRaisesRegex(ValueError, "outside the model package"):
                resolve_session_state_path(
                    package, training, package / "checkpoints" / "latest_checkpoint.pt"
                )

    def test_session_state_must_be_outside_training_workspace_too(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            training = root / "training"
            package.mkdir()
            training.mkdir()
            with self.assertRaisesRegex(ValueError, "outside both"):
                resolve_session_state_path(
                    package, training, training / "checkpoints" / "session.pt"
                )

    def test_session_state_rejects_directory_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            package.mkdir()
            target = root / "session-directory"
            target.mkdir()
            with self.assertRaises(IsADirectoryError):
                resolve_session_state_path(package, None, target)


if __name__ == "__main__":
    unittest.main()
