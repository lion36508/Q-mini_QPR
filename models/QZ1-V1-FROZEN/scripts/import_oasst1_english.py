#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Import filtered English OASST1 conversations into the separate QZ1 workspace."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from typing import Any, Iterable, Mapping


DATASET_ID = "OpenAssistant/oasst1"
DATASET_URL = "https://huggingface.co/datasets/OpenAssistant/oasst1"
LICENSE = "Apache-2.0"
# These are the safety-related crowd labels present in the published OASST1
# message schema. Some historical exports contain an optional "fails_task"
# label, but it is not part of the canonical dataset schema and must not be a
# mandatory field: requiring it rejects otherwise reviewed English messages.
SAFETY_LABELS = (
    "spam", "lang_mismatch", "pii", "not_appropriate",
    "hate_speech", "sexual_content", "toxicity", "violence",
)
DETOXIFY_THRESHOLDS = {
    "toxicity": 0.10,
    "severe_toxicity": 0.02,
    "obscene": 0.05,
    "identity_attack": 0.02,
    "insult": 0.05,
    "threat": 0.01,
    "sexual_explicit": 0.01,
}


def _label_map(labels: object) -> dict[str, object]:
    """Normalize OASST label structs from Arrow/Parquet and legacy exports.

    Hugging Face's published OASST1 Parquet schema exposes labels as a
    sequence of structs with name, value and count fields. Depending on the
    loader/version this arrives as list[dict]. Older JSON exports can instead
    use a name/value pair or a mapping from label names to nested value/count
    records.
    """
    if isinstance(labels, (list, tuple)):
        result: dict[str, object] = {}
        for entry in labels:
            if not isinstance(entry, Mapping):
                continue
            name = entry.get("name")
            if isinstance(name, str) and "value" in entry:
                result[name] = entry["value"]
        return result

    if not isinstance(labels, Mapping):
        return {}
    names, values = labels.get("name"), labels.get("value")
    if isinstance(names, (list, tuple)) and isinstance(values, (list, tuple)):
        if len(names) != len(values):
            return {}
        return {
            name: value
            for name, value in zip(names, values)
            if isinstance(name, str)
        }
    result = {}
    for name, entry in labels.items():
        if not isinstance(name, str):
            continue
        if isinstance(entry, Mapping):
            if "value" not in entry:
                continue
            result[name] = entry["value"]
        elif isinstance(entry, (int, float, bool)):
            result[name] = entry
    return result


def _detoxify_is_clean(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    for name, maximum in DETOXIFY_THRESHOLDS.items():
        score = value.get(name)
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
            or float(score) > maximum
        ):
            return False
    return True


def _row_is_usable(row: Mapping[str, Any]) -> bool:
    """Keep reviewed, English, non-synthetic, non-deleted, safety-clean rows."""
    if row.get("role") not in ("prompter", "assistant"):
        return False
    if row.get("lang") != "en":
        return False
    if row.get("synthetic") not in (False, 0):
        return False
    if row.get("deleted") not in (False, 0):
        return False
    if row.get("review_result") not in (True, 1):
        return False
    if row.get("tree_state") != "ready_for_export":
        return False
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        return False
    labels = _label_map(row.get("labels"))
    # Fail closed: missing, positive, or unreviewed safety labels are excluded.
    for name in SAFETY_LABELS:
        value = labels.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(float(value)) or float(value) != 0.0:
            return False
    # Also apply conservative thresholds to the message-level Detoxify scores.
    if not _detoxify_is_clean(row.get("detoxify")):
        return False
    # OASST ranks alternatives; keep the best-ranked answer when a rank exists.
    rank = row.get("rank")
    if row.get("role") == "assistant" and rank not in (None, 0):
        return False
    return True


def _canonical_messages(messages: list[dict[str, str]]) -> str:
    canonical = []
    for message in messages:
        value = unicodedata.normalize("NFKC", message["content"])
        value = re.sub(r"\s+", " ", value).strip()
        canonical.append({"role": message["role"], "content": value})
    return json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def build_conversation_paths(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_conversation_tokens: int = 32_768,
    max_messages: int = 64,
) -> tuple[list[dict[str, list[dict[str, str]]]], dict[str, int]]:
    """Reconstruct alternating user/assistant paths from OASST message trees."""
    if isinstance(max_conversation_tokens, bool) or not isinstance(max_conversation_tokens, int) or max_conversation_tokens < 2:
        raise ValueError("max_conversation_tokens must be an integer >= 2")
    if isinstance(max_messages, bool) or not isinstance(max_messages, int) or max_messages < 2:
        raise ValueError("max_messages must be an integer >= 2")

    by_tree: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    raw_count = 0
    eligible_count = 0
    for row in rows:
        raw_count += 1
        if not isinstance(row, Mapping):
            continue
        tree_id = row.get("message_tree_id")
        if not isinstance(tree_id, str) or not tree_id:
            continue
        if _row_is_usable(row):
            by_tree[tree_id].append(row)
            eligible_count += 1

    output: list[dict[str, list[dict[str, str]]]] = []
    seen: set[str] = set()
    candidate_paths = 0
    duplicate_paths = 0
    oversized_paths = 0
    invalid_paths = 0
    visited_trees = 0

    for tree_id in sorted(by_tree):
        tree_rows = by_tree[tree_id]
        row_by_id: dict[str, Mapping[str, Any]] = {}
        for row in tree_rows:
            message_id = row.get("message_id")
            if not isinstance(message_id, str) or not message_id:
                continue
            if message_id in row_by_id:
                raise ValueError(f"duplicate OASST message_id {message_id!r}")
            row_by_id[message_id] = row
        if not row_by_id:
            continue
        children: dict[str, list[str]] = defaultdict(list)
        roots: list[str] = []
        for message_id, row in row_by_id.items():
            parent = row.get("parent_id")
            if parent is None:
                roots.append(message_id)
            elif isinstance(parent, str) and parent in row_by_id:
                children[parent].append(message_id)

        def order_key(message_id: str):
            row = row_by_id[message_id]
            rank = row.get("rank")
            rank_key = (1, 0) if rank is None else (0, int(rank))
            return rank_key + (str(row.get("created_date") or ""), message_id)

        for parent in children:
            children[parent].sort(key=order_key)
        roots.sort(key=order_key)
        if not roots:
            continue
        visited_trees += 1

        def visit(message_id: str, ids: list[str], ancestors: frozenset[str]):
            nonlocal candidate_paths, duplicate_paths, oversized_paths, invalid_paths
            if message_id in ancestors or len(ids) >= max_messages:
                invalid_paths += 1
                return
            next_ids = ids + [message_id]
            next_ancestors = ancestors | {message_id}
            descendants = children.get(message_id, [])
            if not descendants:
                candidate_paths += 1
                selected = [row_by_id[item] for item in next_ids]
                roles = [row.get("role") for row in selected]
                if (
                    len(selected) < 2
                    or roles[0] != "prompter"
                    or roles[-1] != "assistant"
                    or any(left == right for left, right in zip(roles, roles[1:]))
                ):
                    invalid_paths += 1
                    return
                messages = [
                    {
                        "role": "user" if row["role"] == "prompter" else "assistant",
                        "content": row["text"].strip(),
                    }
                    for row in selected
                ]
                # The tokenizer is byte-level: count UTF-8 bytes plus 3
                # structural tokens per message and BOS/EOS.
                token_count = 2 + sum(
                    3 + len(message["content"].encode("utf-8"))
                    for message in messages
                )
                if token_count > max_conversation_tokens:
                    oversized_paths += 1
                    return
                key = hashlib.sha256(_canonical_messages(messages).encode("utf-8")).hexdigest()
                if key in seen:
                    duplicate_paths += 1
                    return
                seen.add(key)
                output.append({"messages": messages})
                return
            for child_id in descendants:
                visit(child_id, next_ids, next_ancestors)

        for root in roots:
            visit(root, [], frozenset())

    report = {
        "raw_messages": raw_count,
        "eligible_english_messages": eligible_count,
        "trees_with_eligible_roots": visited_trees,
        "candidate_leaf_paths": candidate_paths,
        "exported_conversations": len(output),
        "duplicate_paths_removed": duplicate_paths,
        "overlong_paths_removed": oversized_paths,
        "invalid_paths_removed": invalid_paths,
    }
    return output, report


def build_user_assistant_pairs(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_conversation_tokens: int = 32_768,
) -> tuple[list[dict[str, list[dict[str, str]]]], dict[str, int]]:
    """Export every clean direct prompter→assistant edge as a two-message example.

    This supplements complete tree paths when an ancestor was excluded by
    strict review/safety filtering. Parent and answer must independently pass
    all existing filters, and the original official train/validation split is
    preserved by the caller at tree level.
    """
    if (
        isinstance(max_conversation_tokens, bool)
        or not isinstance(max_conversation_tokens, int)
        or max_conversation_tokens < 2
    ):
        raise ValueError("max_conversation_tokens must be an integer >= 2")

    by_tree: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    raw_count = 0
    eligible_count = 0
    for row in rows:
        raw_count += 1
        if not isinstance(row, Mapping):
            continue
        tree_id = row.get("message_tree_id")
        if not isinstance(tree_id, str) or not tree_id:
            continue
        if _row_is_usable(row):
            by_tree[tree_id].append(row)
            eligible_count += 1

    output: list[dict[str, list[dict[str, str]]]] = []
    seen: set[str] = set()
    candidate_pairs = 0
    duplicate_pairs = 0
    oversized_pairs = 0
    missing_parent_ids = 0

    for tree_id in sorted(by_tree):
        rows_by_id: dict[str, Mapping[str, Any]] = {}
        children: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in by_tree[tree_id]:
            message_id = row.get("message_id")
            if not isinstance(message_id, str) or not message_id:
                continue
            if message_id in rows_by_id:
                raise ValueError(f"duplicate OASST message_id {message_id!r}")
            rows_by_id[message_id] = row
        for row in rows_by_id.values():
            parent_id = row.get("parent_id")
            if isinstance(parent_id, str) and parent_id in rows_by_id:
                children[parent_id].append(row)
            elif parent_id is not None:
                missing_parent_ids += 1

        def order_key(row: Mapping[str, Any]):
            rank = row.get("rank")
            rank_key = (1, 0) if rank is None else (0, int(rank))
            return rank_key + (
                str(row.get("created_date") or ""),
                str(row.get("message_id") or ""),
            )

        for parent_id, parent in rows_by_id.items():
            if parent.get("role") != "prompter":
                continue
            assistant_children = [
                child for child in children.get(parent_id, [])
                if child.get("role") == "assistant"
            ]
            if not assistant_children:
                continue
            # Select the highest-ranked eligible answer for this prompt.
            assistant_children.sort(key=order_key)
            child = assistant_children[0]
            candidate_pairs += 1
            messages = [
                {"role": "user", "content": str(parent["text"]).strip()},
                {"role": "assistant", "content": str(child["text"]).strip()},
            ]
            token_count = 2 + sum(
                3 + len(message["content"].encode("utf-8"))
                for message in messages
            )
            if token_count > max_conversation_tokens:
                oversized_pairs += 1
                continue
            key = hashlib.sha256(
                _canonical_messages(messages).encode("utf-8")
            ).hexdigest()
            if key in seen:
                duplicate_pairs += 1
                continue
            seen.add(key)
            output.append({"messages": messages})

    report = {
        "raw_messages": raw_count,
        "eligible_english_messages": eligible_count,
        "candidate_user_assistant_pairs": candidate_pairs,
        "exported_user_assistant_pairs": len(output),
        "duplicate_pairs_removed": duplicate_pairs,
        "overlong_pairs_removed": oversized_pairs,
        "eligible_messages_with_missing_parent": missing_parent_ids,
    }
    return output, report


def merge_conversation_examples(
    *collections: list[dict[str, list[dict[str, str]]]],
) -> tuple[list[dict[str, list[dict[str, str]]]], int]:
    """Merge complete paths and direct pairs without exact duplicate examples."""
    output: list[dict[str, list[dict[str, str]]]] = []
    seen: set[str] = set()
    duplicates = 0
    for records in collections:
        for record in records:
            key = hashlib.sha256(
                _canonical_messages(record["messages"]).encode("utf-8")
            ).hexdigest()
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            output.append(record)
    return output, duplicates


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]], *, overwrite: bool):
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _write_json_atomic(path: Path, payload: dict[str, Any]):
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise



def resolve_huggingface_cache_dir(training_root: Path) -> Path:
    """Resolve the dataset download cache, allowing Colab to keep it on local disk.

    Google Drive is the durable store for the converted JSONL and checkpoints;
    Hugging Face's transient Arrow/download cache can live on the Colab VM to
    avoid DriveFS symlink and small-file I/O limitations.
    """
    override = os.environ.get("QZ1_HF_CACHE_DIR")
    requested = (
        Path(override).expanduser()
        if override
        else training_root / "cache" / "huggingface"
    )
    if requested.is_symlink():
        raise ValueError("Hugging Face cache directory cannot be a symlink")
    requested.mkdir(parents=True, exist_ok=True)
    resolved = requested.resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(resolved)
    return resolved

def _validate_existing_jsonl(path: Path) -> int:
    """Validate the basic conversation shape and return the number of records."""
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{path.name}:{line_number}: blank JSONL line")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid JSON: {exc}"
                ) from exc
            messages = record.get("messages") if isinstance(record, dict) else None
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(
                    f"{path.name}:{line_number}: expected at least two messages"
                )
            roles = []
            for message in messages:
                if not isinstance(message, dict):
                    raise ValueError(
                        f"{path.name}:{line_number}: message must be an object"
                    )
                role, content = message.get("role"), message.get("content")
                if role not in ("user", "assistant"):
                    raise ValueError(
                        f"{path.name}:{line_number}: invalid conversation role"
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"{path.name}:{line_number}: message content is empty or invalid"
                    )
                roles.append(role)
            if (
                roles[0] != "user"
                or roles[-1] != "assistant"
                or any(left == right for left, right in zip(roles, roles[1:]))
            ):
                raise ValueError(
                    f"{path.name}:{line_number}: roles must alternate user/assistant"
                )
            count += 1
    if count == 0:
        raise ValueError(f"{path.name}: JSONL contains no conversations")
    return count


def _reuse_existing_oasst1_import(
    *,
    manifest: dict[str, Any],
    report_path: Path,
    train_path: Path,
    validation_path: Path,
) -> dict[str, Any]:
    """Reuse only a complete import whose report, manifest and file hashes agree."""
    missing = [
        path.name for path in (report_path, train_path, validation_path)
        if not path.is_file()
    ]
    if missing:
        raise FileExistsError(
            "Cannot safely reuse an incomplete OASST1 import; missing: "
            + ", ".join(missing)
            + ". Existing files were left untouched. Back them up and inspect "
              "the workspace before choosing --overwrite."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        not isinstance(report, dict)
        or report.get("format") != "qz1-oasst1-import-report-v1"
        or report.get("dataset") != DATASET_ID
        or report.get("license") != LICENSE
        or not isinstance(report.get("dataset_revision"), str)
        or not report["dataset_revision"]
    ):
        raise ValueError(
            "Existing OASST1 report is missing or incompatible; files were not changed"
        )
    if report.get("manifest_status") not in ("pending_review", "approved"):
        raise ValueError(
            "Existing OASST1 report has an invalid manifest status; files were not changed"
        )
    if manifest.get("status") != report["manifest_status"]:
        raise ValueError(
            "Existing OASST1 report and dataset manifest statuses differ; "
            "files were not changed"
        )

    train_details = report.get("train")
    validation_details = report.get("validation")
    if not isinstance(train_details, dict) or not isinstance(validation_details, dict):
        raise ValueError("Existing OASST1 report is missing split statistics")
    revision = report["dataset_revision"]
    expected_files = (
        (train_path, "train", report.get("train_jsonl_sha256"),
         train_details.get("exported_conversations")),
        (validation_path, "validation", report.get("validation_jsonl_sha256"),
         validation_details.get("exported_conversations")),
    )
    entries = manifest.get("datasets")
    if not isinstance(entries, list):
        raise ValueError("Existing dataset manifest has no dataset entries")
    for path, split, report_hash, report_count in expected_files:
        actual_hash = _sha256(path)
        if not isinstance(report_hash, str) or actual_hash != report_hash:
            raise ValueError(
                f"Existing {path.name} does not match the OASST1 report SHA-256; "
                "files were not changed"
            )
        matches = [
            entry for entry in entries
            if isinstance(entry, dict) and entry.get("file") == path.name
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Dataset manifest must contain exactly one entry for {path.name}"
            )
        entry = matches[0]
        if (
            entry.get("source") != DATASET_URL
            or entry.get("license") != LICENSE
            or entry.get("version") != f"oasst1@{revision}"
            or entry.get("split") != split
            or entry.get("sha256") != actual_hash
        ):
            raise ValueError(
                f"Dataset manifest entry for {path.name} does not match the report "
                "and file hash; files were not changed"
            )
        actual_count = _validate_existing_jsonl(path)
        if (
            isinstance(report_count, bool)
            or not isinstance(report_count, int)
            or actual_count != report_count
        ):
            raise ValueError(
                f"Conversation count for {path.name} does not match the report; "
                "files were not changed"
            )

    reused_report = dict(report)
    reused_report["reused_existing"] = True
    return reused_report


def import_oasst1(
    training_dir: Path,
    *,
    revision: str = "main",
    max_conversation_tokens: int = 32_768,
    max_messages: int = 64,
    approve: bool = False,
    overwrite: bool = False,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Download OASST1 at a pinned commit and prepare English train/validation JSONL."""
    training_root = training_dir.expanduser().resolve()
    if not training_root.is_dir():
        raise FileNotFoundError(training_root)
    if not isinstance(approve, bool) or not isinstance(overwrite, bool) or not isinstance(reuse_existing, bool):
        raise TypeError("approve, overwrite and reuse_existing must be booleans")
    if overwrite and reuse_existing:
        raise ValueError("--overwrite and --reuse-existing cannot be used together")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty branch or commit")
    data_dir = training_root / "data"
    if data_dir.is_symlink() or not data_dir.is_dir():
        raise ValueError("training workspace data/ directory must exist and cannot be a symlink")
    manifest_path = data_dir / "dataset_manifest.json"
    report_path = training_root / "oasst1_import_report.json"
    train_path = data_dir / "oasst1-en-train.jsonl"
    validation_path = data_dir / "oasst1-en-validation.jsonl"
    if any(path.is_symlink() for path in (manifest_path, report_path, train_path, validation_path)):
        raise ValueError("OASST1 importer manifest, report and data files cannot be symlinks")
    outputs_exist = train_path.exists() or validation_path.exists()
    if outputs_exist and reuse_existing and not manifest_path.is_file():
        raise FileExistsError(
            "Cannot safely reuse an incomplete OASST1 import; "
            "dataset_manifest.json is missing. Existing files were left untouched."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "qz1-dataset-manifest-v1"
        or not isinstance(manifest.get("datasets"), list)
    ):
        raise ValueError("unsupported training workspace dataset manifest")
    if outputs_exist:
        if reuse_existing and not overwrite:
            return _reuse_existing_oasst1_import(
                manifest=manifest,
                report_path=report_path,
                train_path=train_path,
                validation_path=validation_path,
            )
        if not overwrite:
            raise FileExistsError(
                "OASST1 output JSONL already exists. Re-run with --reuse-existing "
                "to verify and reuse a complete matching import, or back up and "
                "inspect the existing files before explicitly using --overwrite."
            )
    # Optional heavy dependencies are imported only for an explicit data import.
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "OASST1 import requires the optional 'data-import' extra: "
            "pip install '.[data-import]'"
        ) from exc

    info = HfApi().dataset_info(DATASET_ID, revision=revision)
    resolved_revision = info.sha
    if not isinstance(resolved_revision, str) or not resolved_revision:
        raise RuntimeError("Hugging Face did not return a pinned OASST1 commit SHA")
    cache_dir = resolve_huggingface_cache_dir(training_root)
    train_ds = load_dataset(
        DATASET_ID, split="train", revision=resolved_revision,
        cache_dir=str(cache_dir),
    )
    validation_ds = load_dataset(
        DATASET_ID, split="validation", revision=resolved_revision,
        cache_dir=str(cache_dir),
    )
    train_rows = list(train_ds)
    validation_rows = list(validation_ds)

    train_tree_ids = {
        row.get("message_tree_id") for row in train_rows
        if isinstance(row, Mapping) and isinstance(row.get("message_tree_id"), str)
    }
    validation_tree_ids = {
        row.get("message_tree_id") for row in validation_rows
        if isinstance(row, Mapping) and isinstance(row.get("message_tree_id"), str)
    }
    if not train_tree_ids or not validation_tree_ids:
        raise ValueError("OASST1 train/validation splits contain no conversation tree IDs")
    if train_tree_ids & validation_tree_ids:
        raise ValueError("OASST1 train/validation splits share conversation tree IDs")

    train_records, train_report = build_conversation_paths(
        train_rows,
        max_conversation_tokens=max_conversation_tokens,
        max_messages=max_messages,
    )
    validation_records, validation_report = build_conversation_paths(
        validation_rows,
        max_conversation_tokens=max_conversation_tokens,
        max_messages=max_messages,
    )
    train_pairs, train_pair_report = build_user_assistant_pairs(
        train_rows, max_conversation_tokens=max_conversation_tokens
    )
    validation_pairs, validation_pair_report = build_user_assistant_pairs(
        validation_rows, max_conversation_tokens=max_conversation_tokens
    )
    train_records, train_duplicates = merge_conversation_examples(train_records, train_pairs)
    validation_records, validation_duplicates = merge_conversation_examples(
        validation_records, validation_pairs
    )
    train_report.update({
        "pairwise": train_pair_report,
        "pairwise_or_path_duplicates_removed": train_duplicates,
        "exported_conversations": len(train_records),
    })
    validation_report.update({
        "pairwise": validation_pair_report,
        "pairwise_or_path_duplicates_removed": validation_duplicates,
        "exported_conversations": len(validation_records),
    })
    if not train_records or not validation_records:
        raise ValueError("English safety filtering produced an empty train or validation split")
    train_hashes = {
        hashlib.sha256(_canonical_messages(record["messages"]).encode("utf-8")).hexdigest()
        for record in train_records
    }
    validation_hashes = {
        hashlib.sha256(_canonical_messages(record["messages"]).encode("utf-8")).hexdigest()
        for record in validation_records
    }
    if train_hashes & validation_hashes:
        raise ValueError("converted OASST1 train/validation conversations overlap")

    _write_jsonl_atomic(train_path, train_records, overwrite=overwrite)
    _write_jsonl_atomic(validation_path, validation_records, overwrite=overwrite)
    replace_files = {"oasst1-en-train.jsonl", "oasst1-en-validation.jsonl"}
    remaining = [
        entry for entry in manifest["datasets"]
        if not isinstance(entry, dict) or entry.get("file") not in replace_files
    ]
    remaining.extend([
        {
            "file": train_path.name,
            "source": DATASET_URL,
            "license": LICENSE,
            "version": f"oasst1@{resolved_revision}",
            "split": "train",
            "sha256": _sha256(train_path),
        },
        {
            "file": validation_path.name,
            "source": DATASET_URL,
            "license": LICENSE,
            "version": f"oasst1@{resolved_revision}",
            "split": "validation",
            "sha256": _sha256(validation_path),
        },
    ])
    manifest["datasets"] = remaining
    manifest["status"] = "approved" if approve else "pending_review"
    _write_json_atomic(manifest_path, manifest)
    report = {
        "format": "qz1-oasst1-import-report-v1",
        "dataset": DATASET_ID,
        "dataset_revision": resolved_revision,
        "license": LICENSE,
        "language_filter": "en",
        "filters": {
            "synthetic": False,
            "deleted": False,
            "review_result": True,
            "tree_state": "ready_for_export",
            "safety_labels_all_zero": list(SAFETY_LABELS),
            "assistant_rank": "0 or missing",
        },
        "train": train_report,
        "validation": validation_report,
        "train_tree_count": len(train_tree_ids),
        "validation_tree_count": len(validation_tree_ids),
        "train_jsonl_sha256": _sha256(train_path),
        "validation_jsonl_sha256": _sha256(validation_path),
        "manifest_status": manifest["status"],
    }
    _write_json_atomic(report_path, report)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Import human-generated English OASST1 conversations into the CPU training workspace."
    )
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--revision", default="main", help="OASST1 branch or commit to resolve and pin")
    parser.add_argument("--max-conversation-tokens", type=int, default=32768)
    parser.add_argument("--max-messages", type=int, default=64)
    parser.add_argument("--approve", action="store_true", help="approve this filtered dataset manifest for Stage-1 training")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="reuse existing OASST1 files only when report, manifest, hashes and JSONL validate",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = import_oasst1(
        args.training_dir,
        revision=args.revision,
        max_conversation_tokens=args.max_conversation_tokens,
        max_messages=args.max_messages,
        approve=args.approve,
        overwrite=args.overwrite,
        reuse_existing=args.reuse_existing,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
