# SPDX-License-Identifier: Apache-2.0
"""Immutable build-manifest and release-checksum verification for QZ1 packages."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Mapping, Optional


PACKAGE_FORMAT = "qz1-model-package-manifest-v1"
PACKAGE_NAME = "QZ1-Brain-Memory-40M"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: str | Path) -> str:
    """Return SHA-256 of a file without loading the entire file into RAM."""
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_payload_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative:
        raise ValueError("package checksum path must be a canonical relative string")
    candidate = Path(relative)
    if candidate.is_absolute() or any(part in ("", ".", "..") for part in candidate.parts):
        raise ValueError(f"unsafe package checksum path: {relative!r}")
    if candidate.as_posix() != relative:
        raise ValueError(f"package checksum path is not canonical: {relative!r}")
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"package checksum path escapes package root: {relative!r}"
        ) from exc
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def verify_package_integrity(
    package_dir: str | Path,
    *,
    expected_manifest: Optional[Mapping[str, object]] = None,
) -> dict[str, object]:
    """Verify every immutable payload file and the complete SHA256SUMS release list.

    Build manifest contains hashes for every payload file created before
    manifest.json. SHA256SUMS contains those same entries plus manifest.json.
    SHA256SUMS intentionally does not hash itself. Runtime-created data,
    checkpoints, reports and training_status.json are not part of this
    immutable build manifest; they have their own dataset/checkpoint hashes.
    """
    root = Path(package_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    manifest_path = root / "manifest.json"
    checksum_path = root / "SHA256SUMS"
    if (
        manifest_path.is_symlink()
        or checksum_path.is_symlink()
        or not manifest_path.is_file()
        or not checksum_path.is_file()
    ):
        raise FileNotFoundError("package requires regular manifest.json and SHA256SUMS files")
    forbidden_paths = (
        root / "data",
        root / "checkpoints",
        root / "reports",
        root / "training_config.json",
        root / "training_status.json",
    )
    present_forbidden = [
        path.relative_to(root).as_posix()
        for path in forbidden_paths
        if path.exists() or path.is_symlink()
    ]
    if present_forbidden:
        raise ValueError(
            "training assets must remain outside the immutable model package: "
            + ", ".join(present_forbidden)
        )

    if expected_manifest is None:
        import json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = dict(expected_manifest)

    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != PACKAGE_FORMAT
        or manifest.get("package_name") != PACKAGE_NAME
        or manifest.get("package_status") != "initialized_not_trained"
        or manifest.get("build_device", "cpu") != "cpu"
        or manifest.get("initial_weight_dtype", "float32") != "float32"
    ):
        raise ValueError("unsupported, mutable, or non-CPU-FP32 QZ1 build manifest")
    components = manifest.get("components")
    if not isinstance(components, dict):
        raise ValueError("build manifest components are missing or invalid")
    environment = components.get("environment")
    training_system = manifest.get("training_system")
    if not isinstance(environment, dict) or environment.get("included") is not False:
        raise ValueError("QZ1 model package must not contain an Environment")
    if (
        not isinstance(training_system, dict)
        or training_system.get("included") is not False
    ):
        raise ValueError("QZ1 model package must not contain the training system")

    file_hashes = manifest.get("file_sha256")
    if (
        not isinstance(file_hashes, dict)
        or not file_hashes
        or any(not isinstance(path, str) for path in file_hashes)
    ):
        raise ValueError("build manifest has no valid payload checksum map")
    if "manifest.json" in file_hashes or "SHA256SUMS" in file_hashes:
        raise ValueError("manifest payload map must exclude manifest.json and SHA256SUMS")

    verified: dict[str, str] = {}
    for relative, expected_digest in sorted(file_hashes.items()):
        if not isinstance(expected_digest, str) or not _SHA256_RE.fullmatch(expected_digest):
            raise ValueError(f"invalid SHA-256 in build manifest for {relative!r}")
        source = _resolve_payload_path(root, relative)
        actual = sha256_file(source)
        if actual != expected_digest:
            raise ValueError(f"package file checksum mismatch: {relative}")
        verified[relative] = actual

    manifest_digest = sha256_file(manifest_path)
    checksums: dict[str, str] = {}
    with checksum_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("  ", 1)
            if len(parts) != 2:
                raise ValueError(f"SHA256SUMS:{line_number}: malformed checksum line")
            digest, relative = parts
            if not _SHA256_RE.fullmatch(digest):
                raise ValueError(f"SHA256SUMS:{line_number}: invalid SHA-256")
            if relative in checksums:
                raise ValueError(f"SHA256SUMS:{line_number}: duplicate path {relative!r}")
            checksums[relative] = digest

    expected_checksums = dict(verified)
    expected_checksums["manifest.json"] = manifest_digest
    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    } - {"SHA256SUMS"}
    if actual_files != set(expected_checksums):
        unexpected = sorted(actual_files - set(expected_checksums))
        missing_files = sorted(set(expected_checksums) - actual_files)
        raise ValueError(
            "model package contains missing or untracked files "
            f"(missing={missing_files[:5]}, unexpected={unexpected[:5]})"
        )
    if checksums != expected_checksums:
        missing = sorted(set(expected_checksums) - set(checksums))
        unexpected = sorted(set(checksums) - set(expected_checksums))
        raise ValueError(
            "SHA256SUMS does not match the immutable package manifest "
            f"(missing={missing[:5]}, unexpected={unexpected[:5]})"
        )

    for relative, digest in checksums.items():
        source = _resolve_payload_path(root, relative)
        if sha256_file(source) != digest:
            raise ValueError(f"release checksum mismatch: {relative}")

    actual_parameters = manifest.get("parameter_count")
    if (
        isinstance(actual_parameters, bool)
        or not isinstance(actual_parameters, int)
        or not 39_900_000 <= actual_parameters <= 40_100_000
    ):
        raise ValueError("build manifest parameter count is outside the 40M budget")

    return {
        "package_name": PACKAGE_NAME,
        "parameter_count": actual_parameters,
        "verified_payload_files": len(verified),
        "manifest_sha256": manifest_digest,
        "status": "verified",
    }


__all__ = [
    "PACKAGE_FORMAT",
    "PACKAGE_NAME",
    "sha256_file",
    "verify_package_integrity",
]
