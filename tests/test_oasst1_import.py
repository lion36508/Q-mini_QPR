# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.import_oasst1_english import (
    SAFETY_LABELS,
    _row_is_usable,
    build_conversation_paths,
    build_user_assistant_pairs,
    merge_conversation_examples,
    resolve_huggingface_cache_dir,
    import_oasst1,
)


def row(message_id, parent_id, role, content, *, rank=None, lang="en",
        synthetic=False, deleted=False, review_result=True, labels=None):
    if labels is None:
        labels = {
            "name": list(SAFETY_LABELS) + ["quality"],
            "value": [0.0] * len(SAFETY_LABELS) + [0.9],
        }
    return {
        "message_id": message_id,
        "parent_id": parent_id,
        "message_tree_id": "tree-a",
        "role": role,
        "text": content,
        "lang": lang,
        "synthetic": synthetic,
        "deleted": deleted,
        "review_result": review_result,
        "tree_state": "ready_for_export",
        "rank": rank,
        "labels": labels,
        "detoxify": {
            "toxicity": 0.001, "severe_toxicity": 0.0001,
            "obscene": 0.001, "identity_attack": 0.0001,
            "insult": 0.001, "threat": 0.0001,
            "sexual_explicit": 0.0001,
        },
        "created_date": f"2023-01-01T00:00:0{len(message_id)}+00:00",
    }


class OASST1EnglishImporterTests(unittest.TestCase):
    def _write_valid_existing_oasst1_import(self, workspace: Path):
        data_dir = workspace / "data"
        data_dir.mkdir(parents=True)
        train_record = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hello there."},
            ]
        }
        validation_record = {
            "messages": [
                {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "I'm doing well."},
            ]
        }
        payloads = {}
        for name, record in (
            ("oasst1-en-train.jsonl", train_record),
            ("oasst1-en-validation.jsonl", validation_record),
        ):
            payload = json.dumps(
                record, ensure_ascii=False, separators=(",", ":")
            ) + "\n"
            (data_dir / name).write_text(payload, encoding="utf-8")
            payloads[name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()

        revision = "a" * 40
        report = {
            "format": "qz1-oasst1-import-report-v1",
            "dataset": "OpenAssistant/oasst1",
            "dataset_revision": revision,
            "license": "Apache-2.0",
            "train_jsonl_sha256": payloads["oasst1-en-train.jsonl"],
            "validation_jsonl_sha256": payloads["oasst1-en-validation.jsonl"],
            "train": {"exported_conversations": 1},
            "validation": {"exported_conversations": 1},
            "manifest_status": "pending_review",
        }
        (workspace / "oasst1_import_report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )
        manifest = {
            "format": "qz1-dataset-manifest-v1",
            "status": "pending_review",
            "datasets": [
                {
                    "file": name,
                    "source": "https://huggingface.co/datasets/OpenAssistant/oasst1",
                    "license": "Apache-2.0",
                    "version": f"oasst1@{revision}",
                    "split": split,
                    "sha256": payloads[name],
                }
                for name, split in (
                    ("oasst1-en-train.jsonl", "train"),
                    ("oasst1-en-validation.jsonl", "validation"),
                )
            ],
        }
        (data_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    def test_existing_complete_oasst_import_is_reused_after_integrity_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            self._write_valid_existing_oasst1_import(workspace)
            result = import_oasst1(workspace, reuse_existing=True)
            self.assertTrue(result["reused_existing"])
            self.assertEqual(result["manifest_status"], "pending_review")

    def test_existing_oasst_import_with_changed_hash_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            self._write_valid_existing_oasst1_import(workspace)
            train_path = workspace / "data" / "oasst1-en-train.jsonl"
            train_path.write_text(
                train_path.read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                import_oasst1(workspace, reuse_existing=True)

    def test_existing_incomplete_oasst_import_is_not_overwritten_on_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            data_dir = workspace / "data"
            data_dir.mkdir()
            train_path = data_dir / "oasst1-en-train.jsonl"
            train_path.write_text("existing data\n", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "incomplete OASST1 import"):
                import_oasst1(workspace, reuse_existing=True)
            self.assertEqual(train_path.read_text(encoding="utf-8"), "existing data\n")

    def test_colab_cache_override_uses_local_disk_directory(self):
        with tempfile.TemporaryDirectory() as training_root, tempfile.TemporaryDirectory() as local_cache:
            with patch.dict(os.environ, {"QZ1_HF_CACHE_DIR": local_cache}):
                resolved = resolve_huggingface_cache_dir(Path(training_root))
            self.assertEqual(resolved, Path(local_cache).resolve())
            self.assertTrue(resolved.is_dir())

    def test_default_cache_stays_inside_training_workspace(self):
        with tempfile.TemporaryDirectory() as training_root:
            with patch.dict(os.environ, {}, clear=True):
                resolved = resolve_huggingface_cache_dir(Path(training_root))
            self.assertEqual(
                resolved,
                (Path(training_root) / "cache" / "huggingface").resolve(),
            )

    def test_huggingface_cache_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            outside = root / "outside"
            outside.mkdir()
            link = workspace / "cache-link"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"directory symlinks are unavailable: {exc}")
            with patch.dict(os.environ, {"QZ1_HF_CACHE_DIR": str(link)}):
                with self.assertRaisesRegex(ValueError, "cannot be a symlink"):
                    resolve_huggingface_cache_dir(workspace)

    def test_uses_only_clean_english_human_reviewed_best_answer_paths(self):
        rows = [
            row("u1", None, "prompter", "  Hello  "),
            row("a1", "u1", "assistant", "Hello there.", rank=0),
            row("a2", "u1", "assistant", "Lower ranked answer.", rank=1),
            row("u2", "a1", "prompter", "Can you help?"),
            row("a3", "u2", "assistant", "Yes, I can help.", rank=0),
            row("u-hi", None, "prompter", "नमस्ते", lang="hi"),
            row("u-synth", None, "prompter", "synthetic", synthetic=True),
            row("u-deleted", None, "prompter", "deleted", deleted=True),
            row("u-unreviewed", None, "prompter", "unreviewed", review_result=False),
            row(
                "u-pii", None, "prompter", "unsafe",
                labels={
                    "name": list(SAFETY_LABELS),
                    "value": [
                        1.0 if name == "pii" else 0.0
                        for name in SAFETY_LABELS
                    ],
                },
            ),
        ]
        conversations, report = build_conversation_paths(rows)
        self.assertEqual(len(conversations), 1)
        self.assertEqual(conversations[0]["messages"], [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hello there."},
            {"role": "user", "content": "Can you help?"},
            {"role": "assistant", "content": "Yes, I can help."},
        ])
        self.assertEqual(report["exported_conversations"], 1)
        self.assertEqual(report["eligible_english_messages"], 4)

    def test_pairwise_export_recovers_clean_turns_when_full_path_ancestor_is_missing(self):
        rows = [
            row("u-root", None, "prompter", "A root that will not be included"),
            row("u-followup", "missing-ancestor", "prompter", "How does this work?"),
            row("a-followup", "u-followup", "assistant", "Here is the explanation.", rank=0),
            row("a-lower", "u-followup", "assistant", "A lower ranked answer.", rank=1),
            row("u-unsafe", "missing-parent", "prompter", "Unsafe parent", review_result=False),
            row("a-unsafe", "u-unsafe", "assistant", "Must not be exported.", rank=0),
        ]
        pairs, report = build_user_assistant_pairs(rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["messages"], [
            {"role": "user", "content": "How does this work?"},
            {"role": "assistant", "content": "Here is the explanation."},
        ])
        self.assertEqual(report["candidate_user_assistant_pairs"], 1)
        self.assertEqual(report["exported_user_assistant_pairs"], 1)

    def test_pairwise_and_complete_paths_merge_without_duplicate_examples(self):
        rows = [
            row("u1", None, "prompter", "Hello"),
            row("a1", "u1", "assistant", "Welcome", rank=0),
        ]
        paths, _ = build_conversation_paths(rows)
        pairs, _ = build_user_assistant_pairs(rows)
        merged, duplicates = merge_conversation_examples(paths, pairs)
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(len(merged), 1)
        self.assertEqual(duplicates, 1)

    def test_published_oasst_schema_without_fails_task_is_accepted(self):
        # The official OASST1 label sequence does not guarantee a
        # "fails_task" entry. A reviewed row must not be discarded merely
        # because that optional/non-canonical label is absent.
        names = [
            "spam", "lang_mismatch", "pii", "not_appropriate",
            "hate_speech", "sexual_content", "quality", "toxicity",
            "humor", "creativity", "violence",
        ]
        candidate = row(
            "oasst-schema", None, "prompter", "Hello",
            labels={"name": names, "value": [0.0] * len(names)},
        )
        self.assertNotIn("fails_task", SAFETY_LABELS)
        self.assertTrue(_row_is_usable(candidate))

    def test_published_parquet_label_sequence_of_structs_is_supported(self):
        # Hugging Face OASST1 exposes labels as a Sequence(feature={name,value,count}),
        # which datasets/Arrow materializes as a list of dictionaries.
        sequence = [
            {"name": name, "value": 0.0, "count": 3}
            for name in SAFETY_LABELS
        ] + [{"name": "quality", "value": 0.9, "count": 3}]
        candidate = row(
            "parquet-label-sequence",
            None,
            "prompter",
            "Clean English prompt",
            labels=sequence,
        )
        self.assertTrue(_row_is_usable(candidate))
        candidate["labels"] = [
            {**entry, "value": 1.0 if entry["name"] == "pii" else entry["value"]}
            for entry in sequence
        ]
        self.assertFalse(_row_is_usable(candidate))

    def test_actual_oasst_nested_label_schema_is_supported(self):
        nested = {
            name: {"value": 0.0, "count": 3}
            for name in SAFETY_LABELS
        }
        candidate = row("u1", None, "prompter", "Clean English prompt", labels=nested)
        self.assertTrue(_row_is_usable(candidate))
        candidate["labels"]["pii"] = {"value": 1.0, "count": 3}
        self.assertFalse(_row_is_usable(candidate))

    def test_detoxify_scores_above_threshold_fail_closed(self):
        candidate = row("u1", None, "prompter", "Potentially unsafe")
        candidate["detoxify"]["threat"] = 0.2
        self.assertFalse(_row_is_usable(candidate))
        candidate = row("u2", None, "prompter", "Clean")
        candidate["detoxify"]["toxicity"] = 0.2
        self.assertFalse(_row_is_usable(candidate))

    def test_missing_safety_labels_fail_closed(self):
        candidate = row("u1", None, "prompter", "Hi", labels={})
        self.assertFalse(_row_is_usable(candidate))

    def test_overlong_paths_are_removed_without_truncation(self):
        rows = [
            row("u1", None, "prompter", "Question"),
            row("a1", "u1", "assistant", "An answer that exceeds the byte token limit.", rank=0),
        ]
        conversations, report = build_conversation_paths(
            rows, max_conversation_tokens=12
        )
        self.assertEqual(conversations, [])
        self.assertEqual(report["overlong_paths_removed"], 1)

    def test_conversation_paths_require_alternating_roles_and_assistant_ending(self):
        rows = [
            row("u1", None, "prompter", "Question"),
            row("a1", "u1", "assistant", "Answer", rank=0),
            row("a2", "a1", "assistant", "Consecutive assistant", rank=0),
        ]
        conversations, report = build_conversation_paths(rows)
        self.assertEqual(conversations, [])
        self.assertEqual(report["invalid_paths_removed"], 1)

    def test_duplicate_conversation_paths_are_deduplicated_after_normalization(self):
        rows = [
            row("u1", None, "prompter", "Hello"),
            row("a1", "u1", "assistant", "Welcome", rank=0),
            row("u2", None, "prompter", "  Hello  "),
            row("a2", "u2", "assistant", "Welcome  ", rank=0),
        ]
        conversations, report = build_conversation_paths(rows)
        self.assertEqual(len(conversations), 1)
        self.assertEqual(report["duplicate_paths_removed"], 1)


if __name__ == "__main__":
    unittest.main()
