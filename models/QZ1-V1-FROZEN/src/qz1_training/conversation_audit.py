# SPDX-License-Identifier: Apache-2.0
"""Torch-free provenance, path and leakage checks for QZ1 conversation data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import unicodedata


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_approved_dataset(
    training_dir: Path,
    relative_name: str,
    *,
    expected_split: str = "train",
) -> tuple[Path, str]:
    """Resolve one approved file inside WORKSPACE/data and verify its digest."""
    invalid_path_message = (
        "dataset filename must be a canonical relative path "
        "inside the training workspace data directory"
    )
    if (
        not isinstance(relative_name, str)
        or not relative_name
        or "\\" in relative_name
        or "\x00" in relative_name
    ):
        raise ValueError(invalid_path_message)
    relative_path = Path(relative_name)
    if (
        relative_path.is_absolute()
        or relative_path.as_posix() != relative_name
        or any(part in ("", ".", "..") for part in relative_path.parts)
        or (relative_path.parts and relative_path.parts[0] == "data")
        or re.match(r"^[A-Za-z]:", relative_name) is not None
    ):
        raise ValueError(invalid_path_message)
    if expected_split not in ("train", "validation"):
        raise ValueError("expected_split must be exactly 'train' or 'validation'")

    workspace_link = Path(training_dir).expanduser()
    if workspace_link.is_symlink():
        raise ValueError("training workspace root must not be a symlink")
    training_root = workspace_link.resolve()
    if not training_root.is_dir():
        raise FileNotFoundError(training_root)
    data_link = training_root / "data"
    if data_link.is_symlink():
        raise ValueError("training workspace data directory must not be a symlink")
    data_root = data_link.resolve()
    try:
        data_root.relative_to(training_root)
    except ValueError as exc:
        raise ValueError("training workspace data directory must remain inside the workspace") from exc
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    candidate = data_root / relative_path
    current = data_root
    for component in relative_path.parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("conversation dataset paths cannot contain symlinks and must remain inside the training workspace data directory")
    source = candidate.resolve()
    try:
        source.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("training JSONL must be inside the training workspace data directory") from exc
    if not source.is_file():
        raise FileNotFoundError(source)

    manifest_link = data_root / "dataset_manifest.json"
    if manifest_link.is_symlink():
        raise ValueError("dataset manifest must not be a symlink")
    manifest_path = manifest_link.resolve()
    try:
        manifest_path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("dataset manifest must remain inside the training workspace data directory") from exc
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    digest = sha256_file(source)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != "qz1-dataset-manifest-v1":
        raise ValueError("unsupported dataset manifest")
    if manifest.get("status") != "approved":
        raise ValueError("dataset manifest status must be 'approved' before training")
    datasets = manifest.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError("dataset manifest must contain a datasets list")
    matches = [
        entry for entry in datasets
        if isinstance(entry, dict) and entry.get("file") == relative_name
    ]
    if len(matches) != 1:
        raise ValueError("dataset manifest must contain exactly one entry for this file")
    entry = matches[0]
    for key in ("source", "license", "version", "split", "sha256"):
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            raise ValueError(f"dataset manifest entry requires non-empty {key}")
    if entry["split"] != expected_split:
        raise ValueError(
            f"dataset manifest entry must have split={expected_split!r}, "
            f"not {entry['split']!r}"
        )
    if entry["sha256"].lower() != digest:
        raise ValueError("training JSONL SHA-256 does not match dataset manifest")
    return source, digest


def _canonical_conversation_hash(
    record: object, *, source: Path, line_number: int
) -> str:
    """Hash normalized role/content pairs for exact and whitespace deduplication."""
    if not isinstance(record, dict) or set(record) != {"messages"}:
        raise ValueError(f"{source}:{line_number}: expected exactly a messages field")
    messages = record["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{source}:{line_number}: messages must be a non-empty list")
    canonical = []
    for index, message in enumerate(messages):
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(
                f"{source}:{line_number}: message {index} requires string role and content"
            )
        normalized_content = unicodedata.normalize("NFKC", message["content"])
        normalized_content = re.sub(r"\s+", " ", normalized_content).strip()
        canonical.append({"role": message["role"], "content": normalized_content})
    encoded = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def audit_conversation_splits(
    train_path: Path,
    validation_path: Path,
) -> dict[str, int]:
    """Reject duplicates within either split and exact/normalized cross-split leakage."""
    with tempfile.TemporaryDirectory(prefix="qz1-split-audit-") as temporary:
        database_path = Path(temporary) / "conversation-fingerprints.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            connection.execute("CREATE TABLE train_fingerprints (digest TEXT PRIMARY KEY)")
            connection.execute("CREATE TABLE validation_fingerprints (digest TEXT PRIMARY KEY)")
            train_count = 0
            with train_path.open("r", encoding="utf-8", errors="strict") as handle:
                for line_number, raw in enumerate(handle, start=1):
                    if not raw.strip():
                        continue
                    try:
                        record = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{train_path}:{line_number}: invalid JSONL record") from exc
                    digest = _canonical_conversation_hash(
                        record, source=train_path, line_number=line_number
                    )
                    try:
                        connection.execute(
                            "INSERT INTO train_fingerprints(digest) VALUES (?)", (digest,)
                        )
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(
                            f"{train_path}:{line_number}: duplicate training conversation"
                        ) from exc
                    train_count += 1
            connection.commit()

            validation_count = 0
            with validation_path.open("r", encoding="utf-8", errors="strict") as handle:
                for line_number, raw in enumerate(handle, start=1):
                    if not raw.strip():
                        continue
                    try:
                        record = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{validation_path}:{line_number}: invalid JSONL record") from exc
                    digest = _canonical_conversation_hash(
                        record, source=validation_path, line_number=line_number
                    )
                    if connection.execute(
                        "SELECT 1 FROM train_fingerprints WHERE digest = ?", (digest,)
                    ).fetchone() is not None:
                        raise ValueError(
                            f"{validation_path}:{line_number}: conversation overlaps training split"
                        )
                    try:
                        connection.execute(
                            "INSERT INTO validation_fingerprints(digest) VALUES (?)", (digest,)
                        )
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(
                            f"{validation_path}:{line_number}: duplicate validation conversation"
                        ) from exc
                    validation_count += 1
            connection.commit()
        finally:
            connection.close()
    if train_count <= 0 or validation_count <= 0:
        raise ValueError("training and validation splits must both contain conversations")
    return {
        "train_conversations": train_count,
        "validation_conversations": validation_count,
    }


def resolve_approved_conversation_splits(
    training_dir: Path,
) -> tuple[Path, Path, str, str, dict[str, int]]:
    """Resolve exactly one approved, pinned JSONL file for each conversation split."""
    workspace = Path(training_dir).expanduser()
    if workspace.is_symlink():
        raise ValueError("training workspace root must not be a symlink")
    root = workspace.resolve()
    data_link = root / "data"
    if data_link.is_symlink() or not data_link.is_dir():
        raise ValueError("training workspace data directory must be a real directory")
    manifest_link = data_link / "dataset_manifest.json"
    if manifest_link.is_symlink() or not manifest_link.is_file():
        raise FileNotFoundError("conversation dataset manifest is missing or unsafe")
    manifest = json.loads(manifest_link.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "qz1-dataset-manifest-v1"
        or manifest.get("status") != "approved"
        or not isinstance(manifest.get("datasets"), list)
    ):
        raise ValueError("conversation dataset manifest must be approved before training")

    selected: dict[str, dict] = {}
    for split in ("train", "validation"):
        matches = [
            entry for entry in manifest["datasets"]
            if isinstance(entry, dict)
            and entry.get("split") == split
            and isinstance(entry.get("file"), str)
            and entry["file"].endswith(".jsonl")
        ]
        if len(matches) != 1:
            raise ValueError(
                f"conversation manifest must contain exactly one .jsonl file for {split}; "
                f"found {len(matches)}"
            )
        selected[split] = matches[0]

    train_entry = selected["train"]
    validation_entry = selected["validation"]
    for field in ("source", "license", "version"):
        left = train_entry.get(field)
        right = validation_entry.get(field)
        if (
            not isinstance(left, str) or not left.strip()
            or not isinstance(right, str) or not right.strip()
            or left != right
        ):
            requirement = "pinned dataset revision" if field == "version" else field
            raise ValueError(
                f"conversation train/validation {requirement} must match and be non-empty"
            )

    train_path, train_digest = resolve_approved_dataset(
        root, train_entry["file"], expected_split="train"
    )
    validation_path, validation_digest = resolve_approved_dataset(
        root, validation_entry["file"], expected_split="validation"
    )
    if train_digest == validation_digest:
        raise ValueError("conversation train and validation files must have different SHA-256 hashes")
    counts = audit_conversation_splits(train_path, validation_path)
    return train_path, validation_path, train_digest, validation_digest, counts
