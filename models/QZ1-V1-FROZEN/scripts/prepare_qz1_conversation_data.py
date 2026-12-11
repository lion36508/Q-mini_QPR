#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate and stage a reviewed casual-chat JSONL pair for QZ1 Stage 1.

Input records use exactly {"messages":[{"role":"user|assistant", "content":"..."}]}.
The tool never generates data, never claims automatic PII/safety filtering, and
always creates a pending-review manifest unless --approval APPROVE is explicit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qz1.conversation_tokenizer import ByteConversationTokenizer  # noqa: E402
from qz1_training.conversation_audit import audit_conversation_splits  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_jsonl(path: Path, tokenizer: ByteConversationTokenizer) -> int:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"input must be a regular non-symlink JSONL file: {path}")
    count = 0
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(record, dict) or set(record) != {"messages"}:
                raise ValueError(
                    f"{path}:{line_number}: expected exactly one 'messages' field"
                )
            messages = record["messages"]
            # Reuse the actual model tokenizer as the schema and supervision oracle.
            # This rejects unsupported roles, malformed messages and missing assistant targets.
            tokenizer.encode_messages(messages, assistant_only_loss=True)
            count += 1
    if count <= 0:
        raise ValueError(f"conversation file is empty: {path}")
    return count


def _copy_atomic(source: Path, destination: Path) -> str:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as output, source.open("rb") as input_handle:
            shutil.copyfileobj(input_handle, output, length=1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return _sha256(destination)


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Exact dataset name and source URL")
    parser.add_argument("--license", required=True, help="Exact license identifier or terms")
    parser.add_argument("--revision", required=True, help="Immutable dataset version/revision")
    parser.add_argument(
        "--approval", choices=("pending", "APPROVE"), default="pending",
        help="Use APPROVE only after manually reviewing license, privacy, safety and samples",
    )
    args = parser.parse_args()

    for name in ("source", "license", "revision"):
        value = getattr(args, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty exact provenance string")

    train = args.train_jsonl.expanduser()
    validation = args.validation_jsonl.expanduser()
    workspace_link = args.training_dir.expanduser()
    if train.is_symlink() or validation.is_symlink() or workspace_link.is_symlink():
        raise ValueError("input files and training workspace must not be symlinks")
    train = train.resolve(strict=True)
    validation = validation.resolve(strict=True)
    workspace = workspace_link.resolve()
    if train == validation:
        raise ValueError("train and validation inputs must be different files")
    if not workspace.is_dir():
        raise FileNotFoundError(f"training workspace does not exist: {workspace}")
    data_link = workspace / "data"
    if data_link.is_symlink() or not data_link.is_dir():
        raise ValueError("training workspace data folder must be a real directory")
    data_dir = data_link.resolve()
    for source_path in (train, validation):
        if source_path == data_dir or data_dir in source_path.parents:
            raise ValueError("input JSONL files must be outside the training workspace data folder")

    manifest_path = data_dir / "dataset_manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("dataset manifest must not be a symlink")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tokenizer = ByteConversationTokenizer()
        train_count = _validate_jsonl(train, tokenizer)
        validation_count = _validate_jsonl(validation, tokenizer)
        split_counts = audit_conversation_splits(train, validation)
        expected = {
            "train": ("curated-chat-train.jsonl", _sha256(train)),
            "validation": ("curated-chat-validation.jsonl", _sha256(validation)),
        }
        entries = manifest.get("datasets") if isinstance(manifest, dict) else None
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != "qz1-dataset-manifest-v1"
            or not isinstance(entries, list)
            or len(entries) != 2
        ):
            raise ValueError("existing dataset manifest is not this curated-chat preparation")
        for split, (filename, digest) in expected.items():
            rows = [
                row for row in entries
                if isinstance(row, dict) and row.get("split") == split
            ]
            target = data_dir / filename
            if (
                len(rows) != 1
                or rows[0].get("file") != filename
                or rows[0].get("source") != args.source
                or rows[0].get("license") != args.license
                or rows[0].get("version") != args.revision
                or rows[0].get("sha256") != digest
                or target.is_symlink()
                or not target.is_file()
                or _sha256(target) != digest
            ):
                raise ValueError("existing curated-chat data/manifest does not match these exact inputs")
        if args.approval == "APPROVE" and manifest.get("status") != "approved":
            manifest["status"] = "approved"
            manifest["approval_note"] = "Explicitly approved by caller after manual review."
            _atomic_json(manifest_path, manifest)
        print(json.dumps({
            "status": manifest.get("status"),
            "train_conversations": train_count,
            "validation_conversations": validation_count,
            "manifest": str(manifest_path),
            "action": "approved_existing_data_without_overwriting" if args.approval == "APPROVE" else "verified_existing_data_no_overwrite",
        }, indent=2, sort_keys=True))
        return 0
    train_name = "curated-chat-train.jsonl"
    validation_name = "curated-chat-validation.jsonl"
    train_target = data_dir / train_name
    validation_target = data_dir / validation_name
    for target in (train_target, validation_target):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"refusing to overwrite existing conversation file: {target}")

    tokenizer = ByteConversationTokenizer()
    train_count = _validate_jsonl(train, tokenizer)
    validation_count = _validate_jsonl(validation, tokenizer)
    # Audit the originals first; no Drive workspace files are written until all
    # validation, strict UTF-8 parsing and train/validation leakage checks pass.
    split_counts = audit_conversation_splits(train, validation)
    if split_counts["train_conversations"] != train_count or split_counts["validation_conversations"] != validation_count:
        raise RuntimeError("conversation audit count disagrees with the tokenizer validation pass")

    train_digest = _copy_atomic(train, train_target)
    try:
        validation_digest = _copy_atomic(validation, validation_target)
        if _sha256(train) != train_digest or _sha256(validation) != validation_digest:
            raise RuntimeError("copied conversation JSONL failed source hash verification")
        status = "approved" if args.approval == "APPROVE" else "pending_review"
        common = {
            "source": args.source,
            "license": args.license,
            "version": args.revision,
        }
        manifest = {
            "format": "qz1-dataset-manifest-v1",
            "status": status,
            "datasets": [
                {
                    "file": train_name, **common, "split": "train",
                    "sha256": train_digest,
                },
                {
                    "file": validation_name, **common, "split": "validation",
                    "sha256": validation_digest,
                },
            ],
            "conversation_counts": split_counts,
            "approval_note": (
                "Explicitly approved by caller after manual review."
                if status == "approved"
                else "Pending manual review of source, license, privacy, safety, samples and split integrity."
            ),
            "automatic_pii_or_safety_filtering": False,
        }
        _atomic_json(manifest_path, manifest)
    except BaseException:
        for target in (train_target, validation_target):
            try:
                target.unlink()
            except FileNotFoundError:
                pass
        raise

    print(json.dumps({
        "status": status,
        "source": args.source,
        "license": args.license,
        "revision": args.revision,
        "train_conversations": train_count,
        "validation_conversations": validation_count,
        "train_sha256": train_digest,
        "validation_sha256": validation_digest,
        "manifest": str(manifest_path),
        "note": (
            "Review provenance, permissions, privacy/PII, safety and examples before training."
            if status == "pending_review"
            else "Manifest explicitly approved; confirm approval reflects your actual review."
        ),
    }, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
