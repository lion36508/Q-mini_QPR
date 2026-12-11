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
    from scripts.train_qz1_40m_cognitive_traces import resolve_trace_dataset
    from scripts.consolidate_qz1_40m_sleep import resolve_sleep_dataset


@unittest.skipIf(torch is None, "optional PyTorch training package is not installed")
class QZ1LaterStageDatasetPathTests(unittest.TestCase):
    def make_workspace(self, root):
        workspace = root / "training"
        data = workspace / "data"
        data.mkdir(parents=True)
        entries = []
        for name, split, text in (
            ("cognitive-train.jsonl", "cognitive_train", '{"input_ids":[257,258],"actions":[{"position":1,"action":"EMIT"}]}\n'),
            ("cognitive-validation.jsonl", "cognitive_validation", '{"input_ids":[257,259],"actions":[{"position":1,"action":"EMIT"}]}\n'),
            ("sleep-replay.jsonl", "sleep_replay", '{"messages":[{"role":"user","content":"Remember this"},{"role":"assistant","content":"Stored."}]}\n'),
            ("sleep-anchor.jsonl", "sleep_anchor", '{"messages":[{"role":"user","content":"Independent anchor"},{"role":"assistant","content":"Stable."}]}\n'),
        ):
            path = data / name
            path.write_text(text, encoding="utf-8")
            entries.append({
                "file": name,
                "source": "test fixture",
                "license": "CC0-1.0",
                "version": "fixture-v1",
                "split": split,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        (data / "dataset_manifest.json").write_text(json.dumps({
            "format": "qz1-dataset-manifest-v1",
            "status": "approved",
            "datasets": entries,
        }), encoding="utf-8")
        return workspace

    def test_stage2_trace_dataset_requires_matching_approved_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.make_workspace(Path(directory))
            path, digest = resolve_trace_dataset(
                workspace, "cognitive-train.jsonl",
                expected_split="cognitive_train",
            )
            self.assertTrue(path.is_file())
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "cognitive_validation"):
                resolve_trace_dataset(
                    workspace, "cognitive-train.jsonl",
                    expected_split="cognitive_validation",
                )

    def test_stage2_trace_dataset_rejects_path_escape_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.make_workspace(root)
            with self.assertRaisesRegex(ValueError, "inside training workspace"):
                resolve_trace_dataset(
                    workspace, "../secret.jsonl",
                    expected_split="cognitive_train",
                )
            outside = root / "outside.jsonl"
            outside.write_text("{}", encoding="utf-8")
            link = workspace / "data" / "cognitive-link.jsonl"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("file symlinks unavailable")
            manifest_path = workspace / "data" / "dataset_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"].append({
                "file": "cognitive-link.jsonl",
                "source": "test fixture",
                "license": "CC0-1.0",
                "version": "fixture-v1",
                "split": "cognitive_train",
                "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
            })
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot contain symlinks"):
                resolve_trace_dataset(
                    workspace, "cognitive-link.jsonl",
                    expected_split="cognitive_train",
                )

    def test_stage4_replay_and_anchor_datasets_use_distinct_manifest_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = self.make_workspace(Path(directory))
            replay, replay_sha = resolve_sleep_dataset(
                workspace, "sleep-replay.jsonl", expected_split="sleep_replay"
            )
            anchor, anchor_sha = resolve_sleep_dataset(
                workspace, "sleep-anchor.jsonl", expected_split="sleep_anchor"
            )
            self.assertTrue(replay.is_file())
            self.assertTrue(anchor.is_file())
            self.assertNotEqual(replay_sha, anchor_sha)
            with self.assertRaisesRegex(ValueError, "sleep_anchor"):
                resolve_sleep_dataset(
                    workspace, "sleep-replay.jsonl", expected_split="sleep_anchor"
                )

    def test_stage4_sleep_dataset_rejects_path_escape_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self.make_workspace(root)
            with self.assertRaisesRegex(ValueError, "inside training workspace"):
                resolve_sleep_dataset(
                    workspace, "../../outside.jsonl", expected_split="sleep_replay"
                )
            outside = root / "outside.jsonl"
            outside.write_text("{}", encoding="utf-8")
            link = workspace / "data" / "sleep-link.jsonl"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("file symlinks unavailable")
            manifest_path = workspace / "data" / "dataset_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"].append({
                "file": "sleep-link.jsonl",
                "source": "test fixture",
                "license": "CC0-1.0",
                "version": "fixture-v1",
                "split": "sleep_replay",
                "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
            })
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot contain symlinks"):
                resolve_sleep_dataset(
                    workspace, "sleep-link.jsonl", expected_split="sleep_replay"
                )


if __name__ == "__main__":
    unittest.main()
