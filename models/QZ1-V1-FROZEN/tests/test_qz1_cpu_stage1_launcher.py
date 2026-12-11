# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts import run_qz1_40m_cpu_stage1 as launcher


class QZ1CPUStage1LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "data").mkdir()
        self.revision = "a" * 40
        self.train = self.root / "data" / launcher.TRAIN_FILE
        self.validation = self.root / "data" / launcher.VALIDATION_FILE
        self.train.write_text(
            '{"messages":[{"role":"user","content":"Hi"},'
            '{"role":"assistant","content":"Hello."}]}\n',
            encoding="utf-8",
        )
        self.validation.write_text(
            '{"messages":[{"role":"user","content":"How are you?"},'
            '{"role":"assistant","content":"I am well."}]}\n',
            encoding="utf-8",
        )
        train_sha = self.digest(self.train)
        validation_sha = self.digest(self.validation)
        self.manifest_path = self.root / "data" / "dataset_manifest.json"
        self.manifest_path.write_text(json.dumps({
            "format": "qz1-dataset-manifest-v1",
            "status": "pending_review",
            "datasets": [
                {
                    "file": launcher.TRAIN_FILE,
                    "source": launcher.DATASET_URL,
                    "license": launcher.DATASET_LICENSE,
                    "version": f"oasst1@{self.revision}",
                    "split": "train",
                    "sha256": train_sha,
                },
                {
                    "file": launcher.VALIDATION_FILE,
                    "source": launcher.DATASET_URL,
                    "license": launcher.DATASET_LICENSE,
                    "version": f"oasst1@{self.revision}",
                    "split": "validation",
                    "sha256": validation_sha,
                },
            ],
        }), encoding="utf-8")
        self.report_path = self.root / "oasst1_import_report.json"
        self.report_path.write_text(json.dumps({
            "format": "qz1-oasst1-import-report-v1",
            "dataset": launcher.DATASET_ID,
            "dataset_revision": self.revision,
            "license": launcher.DATASET_LICENSE,
            "language_filter": "en",
            "filters": {
                "synthetic": False,
                "deleted": False,
                "review_result": True,
                "tree_state": "ready_for_export",
                "safety_labels_all_zero": [
                    "spam", "fails_task", "lang_mismatch", "pii",
                    "not_appropriate", "hate_speech", "sexual_content",
                    "toxicity", "violence",
                ],
                "assistant_rank": "0 or missing",
            },
            "train_jsonl_sha256": train_sha,
            "validation_jsonl_sha256": validation_sha,
            "manifest_status": "pending_review",
        }), encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_pending_dataset_cannot_start_stage1(self):
        with self.assertRaisesRegex(ValueError, "not approved"):
            launcher._approved_oasst1_data(self.root)

    def test_explicit_approval_is_bound_to_import_report_and_file_hashes(self):
        launcher._approve_pending_oasst1(self.root)
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "approved")
        self.assertEqual(report["manifest_status"], "approved")
        self.assertEqual(report["approval"]["status"], "approved")
        launcher._approved_oasst1_data(self.root)

    def test_approval_rejects_changed_dataset_bytes(self):
        self.train.write_text(self.train.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed after import"):
            launcher._approve_pending_oasst1(self.root)

    def test_approval_rejects_wrong_provenance(self):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["datasets"][0]["license"] = "unknown"
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "provenance"):
            launcher._approve_pending_oasst1(self.root)

    def test_model_and_workspace_must_be_disjoint(self):
        model = self.root / "model"
        workspace = model / "workspace"
        with self.assertRaisesRegex(ValueError, "separate, non-nested"):
            launcher._resolve_disjoint_paths(model, workspace)

    def test_equal_model_and_workspace_paths_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "separate, non-nested"):
            launcher._resolve_disjoint_paths(self.root, self.root)


if __name__ == "__main__":
    unittest.main()
