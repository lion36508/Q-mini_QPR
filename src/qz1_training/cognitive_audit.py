# SPDX-License-Identifier: Apache-2.0
"""Torch-free resolver for separately reviewed QZ1 cognitive/ALU trace datasets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_trace_dataset(
    training_dir: Path,
    relative_name: str,
    *,
    expected_split: str,
) -> tuple[Path, str]:
    """Resolve a manifest-approved cognitive JSONL file under workspace/data.

    New workflows use cognitive_dataset_manifest.json so cognitive trace
    approval is independent from the Stage-1 conversation manifest. Existing
    workspaces may continue using the shared dataset_manifest.json.
    """
    if not isinstance(expected_split, str) or not expected_split.startswith("cognitive_"):
        raise ValueError("expected_split must be cognitive_train or cognitive_validation")
    if (
        not isinstance(relative_name, str)
        or not relative_name
        or "\\" in relative_name
        or "\x00" in relative_name
    ):
        raise ValueError("cognitive trace filename must be a canonical relative path inside training workspace data directory")
    relative = Path(relative_name)
    if (
        relative.is_absolute()
        or relative.as_posix() != relative_name
        or any(part in ("", ".", "..") for part in relative.parts)
        or relative.parts[0] == "data"
    ):
        raise ValueError("cognitive trace filename must be a canonical relative path inside training workspace data directory")

    workspace = Path(training_dir).expanduser()
    if workspace.is_symlink() or not workspace.is_dir():
        raise ValueError("training workspace must be an existing real directory")
    root = workspace.resolve()
    data_link = root / "data"
    if data_link.is_symlink() or not data_link.is_dir():
        raise ValueError("training workspace data directory must be a real directory")
    data_root = data_link.resolve()
    try:
        data_root.relative_to(root)
    except ValueError as exc:
        raise ValueError("training workspace data directory escapes the workspace") from exc

    cognitive_manifest = data_root / "cognitive_dataset_manifest.json"
    shared_manifest = data_root / "dataset_manifest.json"
    manifest_path = cognitive_manifest if cognitive_manifest.exists() else shared_manifest
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError("approved cognitive dataset manifest is missing or unsafe")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed_formats = {"qz1-cognitive-dataset-manifest-v1", "qz1-dataset-manifest-v1"}
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") not in allowed_formats
        or manifest.get("status") != "approved"
        or not isinstance(manifest.get("datasets"), list)
    ):
        raise ValueError("cognitive dataset manifest must be approved before Stage-2 training")

    candidate = data_root / relative
    current = candidate
    while current != data_root and data_root in current.parents:
        if current.is_symlink():
            raise ValueError("cognitive trace dataset paths cannot contain symlinks")
        current = current.parent
    source = candidate.resolve()
    try:
        source.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("cognitive trace JSONL must remain inside workspace data/") from exc
    if candidate.is_symlink() or source.is_symlink() or not source.is_file():
        raise FileNotFoundError(source)

    entries = [
        item for item in manifest["datasets"]
        if isinstance(item, dict) and item.get("file") == relative_name
    ]
    if len(entries) != 1:
        raise ValueError("manifest must contain exactly one entry for each cognitive trace file")
    entry = entries[0]
    for field in ("source", "license", "version", "split", "sha256"):
        if not isinstance(entry.get(field), str) or not entry[field].strip():
            raise ValueError(f"cognitive trace manifest requires non-empty {field}")
    if entry["split"] != expected_split:
        raise ValueError(
            f"cognitive trace file {relative_name!r} must have split={expected_split!r}"
        )
    digest = sha256_file(source)
    if len(entry["sha256"]) != 64 or entry["sha256"].lower() != digest:
        raise ValueError(f"cognitive trace SHA-256 mismatch for {relative_name}")
    return source, digest


__all__ = ["resolve_trace_dataset", "sha256_file"]
