#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare and provenance-stamp UTF-8 text for QZ1 byte-level pretraining.

CPU-only preprocessing. It never downloads data, never mixes train/validation,
and defaults to a pending-review manifest. A reviewer must explicitly approve
the source/license and resulting token-stream hashes before training.
"""
from __future__ import annotations

import argparse
import codecs
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect(root: Path) -> list[Path]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"source directory must be a real directory: {root}")
    files = sorted(path for path in root.rglob("*.txt") if path.is_file())
    if not files:
        raise ValueError(f"no .txt files found under {root}")
    for path in files:
        if path.is_symlink():
            raise ValueError(f"symlinked text input is not allowed: {path}")
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"text input escapes source directory: {path}") from exc
    return files



def _source_records(files: list[Path], source_root: Path) -> list[dict[str, object]]:
    """Fingerprint source files without writing or mutating the output folder."""
    records = []
    for path in files:
        digest = hashlib.sha256()
        size = 0
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                decoder.decode(chunk, final=False)
                digest.update(chunk)
                size += len(chunk)
            decoder.decode(b"", final=True)
        records.append({
            "relative_name": path.relative_to(source_root).as_posix(),
            "sha256": digest.hexdigest(),
            "utf8_bytes": size,
        })
    return records


def _existing_preparation(
    output_dir: Path,
    *,
    source: str,
    license_name: str,
    revision: str,
    train_records: list[dict[str, object]],
    validation_records: list[dict[str, object]],
) -> dict[str, object] | None:
    """Verify and reuse an earlier preparation; never silently overwrite it."""
    manifest_path = output_dir / "pretraining_manifest.json"
    if not manifest_path.exists():
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"{output_dir} is non-empty but has no recognized manifest; "
                "inspect it manually and do not overwrite it."
            )
        return None
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("pretraining manifest is missing or unsafe")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != "qz1-byte-pretraining-manifest-v1":
        raise ValueError("existing pretraining manifest has an unsupported format")
    if (
        manifest.get("source") != source
        or manifest.get("license") != license_name
        or manifest.get("revision") != revision
    ):
        raise ValueError("existing pretraining manifest belongs to different source provenance")
    for split, records in (("train", train_records), ("validation", validation_records)):
        stored = manifest.get(f"{split}_sources")
        if stored != records:
            raise ValueError(f"existing pretraining {split} source files differ; refusing overwrite")
        filename = manifest.get(f"{split}_file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"existing pretraining {split} token filename is unsafe")
        token_path = output_dir / filename
        expected_hash = manifest.get(f"{split}_sha256")
        expected_size = manifest.get(f"{split}_tokens")
        if (
            token_path.is_symlink()
            or not token_path.is_file()
            or not isinstance(expected_hash, str)
            or _sha256(token_path) != expected_hash
            or token_path.stat().st_size != expected_size
        ):
            raise ValueError(f"existing pretraining {split} stream failed integrity verification")
    if manifest.get("token_unit") not in (None, "utf8_byte"):
        raise ValueError("existing pretraining token unit is not raw UTF-8 byte")
    if "raw byte" not in str(manifest.get("encoding", "")).lower():
        raise ValueError("existing pretraining manifest does not declare raw byte encoding")
    return manifest


def _write_token_stream(
    files: list[Path], target: Path, *, source_root: Path
) -> tuple[int, str, list[dict[str, object]]]:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
    )
    records = []
    total_bytes = 0
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    try:
        with os.fdopen(descriptor, "wb") as output:
            for path in files:
                file_bytes = 0
                file_hash = hashlib.sha256()
                decoder.reset()
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        decoder.decode(chunk, final=False)
                        file_hash.update(chunk)
                        output.write(chunk)
                        file_bytes += len(chunk)
                        total_bytes += len(chunk)
                    decoder.decode(b"", final=True)
                output.write(b"\n")
                total_bytes += 1
                records.append({
                    "relative_name": path.relative_to(source_root).as_posix(),
                    "sha256": file_hash.hexdigest(),
                    "utf8_bytes": file_bytes,
                })
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return total_bytes, _sha256(target), records


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--approval", choices=("pending", "APPROVE"), default="pending")
    args = parser.parse_args()

    train_root = args.train_dir.expanduser().resolve()
    validation_root = args.validation_dir.expanduser().resolve()
    output_link = args.output_dir.expanduser()
    if output_link.is_symlink():
        raise ValueError("output directory must not be a symlink")
    output_root = output_link.resolve()
    if train_root == validation_root or train_root in validation_root.parents or validation_root in train_root.parents:
        raise ValueError("training and validation source directories must be separate")
    if (
        output_root == train_root or output_root == validation_root
        or output_root in train_root.parents or output_root in validation_root.parents
        or train_root in output_root.parents or validation_root in output_root.parents
    ):
        raise ValueError("output directory must not overlap source directories")
    for name in ("source", "license", "revision"):
        value = getattr(args, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty provenance string")

    train_files = _collect(train_root)
    validation_files = _collect(validation_root)
    train_source_records = _source_records(train_files, train_root)
    validation_source_records = _source_records(validation_files, validation_root)
    if len({item["sha256"] for item in train_source_records}) != len(train_source_records):
        raise ValueError("duplicate source files found inside the training split")
    if len({item["sha256"] for item in validation_source_records}) != len(validation_source_records):
        raise ValueError("duplicate source files found inside the validation split")
    if {item["sha256"] for item in train_source_records} & {item["sha256"] for item in validation_source_records}:
        raise ValueError("identical source text files appear in both train and validation splits")

    output_root.mkdir(parents=True, exist_ok=True)
    if output_root.is_symlink() or not output_root.is_dir():
        raise ValueError("output directory must be a real directory")
    existing = _existing_preparation(
        output_root,
        source=args.source,
        license_name=args.license,
        revision=args.revision,
        train_records=train_source_records,
        validation_records=validation_source_records,
    )
    if existing is not None:
        if args.approval == "APPROVE" and existing.get("status") != "approved":
            existing["status"] = "approved"
            existing["token_unit"] = "utf8_byte"
            existing["approval_note"] = "Explicitly approved by caller after source/license/data review."
            _atomic_json(output_root / "pretraining_manifest.json", existing)
        elif existing.get("token_unit") is None:
            existing["token_unit"] = "utf8_byte"
            _atomic_json(output_root / "pretraining_manifest.json", existing)
        print(json.dumps({
            "status": existing.get("status"),
            "output_dir": str(output_root),
            "train_bytes": existing.get("train_tokens"),
            "validation_bytes": existing.get("validation_tokens"),
            "action": "approved_existing_preparation_without_overwriting_data"
            if args.approval == "APPROVE"
            else "verified_existing_preparation_no_overwrite",
        }, indent=2, sort_keys=True))
        return 0

    train_output = output_root / "train.bin"
    validation_output = output_root / "validation.bin"
    manifest_output = output_root / "pretraining_manifest.json"
    for target in (train_output, validation_output, manifest_output):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"refusing to overwrite existing output: {target}")

    # Count expected output bytes before writing. The stream builder appends one
    # newline per source file, so each validated UTF-8 file contributes bytes+1.
    expected_train_bytes = sum(int(row["utf8_bytes"]) + 1 for row in train_source_records)
    expected_validation_bytes = sum(int(row["utf8_bytes"]) + 1 for row in validation_source_records)
    if expected_train_bytes < 513 or expected_validation_bytes < 513:
        raise ValueError("both token streams must contain at least 513 UTF-8 bytes")

    created_outputs: list[Path] = []
    try:
        train_tokens, train_digest, train_records = _write_token_stream(
            train_files, train_output, source_root=train_root
        )
        created_outputs.append(train_output)
        validation_tokens, validation_digest, validation_records = _write_token_stream(
            validation_files, validation_output, source_root=validation_root
        )
        created_outputs.append(validation_output)
        if train_records != train_source_records or validation_records != validation_source_records:
            raise RuntimeError("source files changed while byte streams were being prepared")
        if train_tokens != expected_train_bytes or validation_tokens != expected_validation_bytes:
            raise RuntimeError("prepared byte-stream size disagrees with validated source byte counts")

        status = "approved" if args.approval == "APPROVE" else "pending_review"
        manifest = {
            "format": "qz1-byte-pretraining-manifest-v1",
            "status": status,
            "source": args.source,
            "license": args.license,
            "revision": args.revision,
            "encoding": "UTF-8 raw byte IDs 0..255; one byte per token; no BPE or lossy normalization",
            "token_unit": "utf8_byte",
            "vocab_size": 272,
            "train_file": "train.bin",
            "train_tokens": train_tokens,
            "train_sha256": train_digest,
            "train_sources": train_records,
            "validation_file": "validation.bin",
            "validation_tokens": validation_tokens,
            "validation_sha256": validation_digest,
            "validation_sources": validation_records,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "approval_note": (
                "Explicitly approved by caller after source/license/data review."
                if status == "approved"
                else "Pending manual source, license, and sample-content review."
            ),
        }
        _atomic_json(manifest_output, manifest)
        created_outputs.append(manifest_output)
    except BaseException:
        # Only remove outputs created by this invocation. Never clear an
        # unrecognized directory or delete pre-existing user files.
        for target in reversed(created_outputs):
            try:
                target.unlink()
            except FileNotFoundError:
                pass
        raise

    print(json.dumps({
        "status": status,
        "output_dir": str(output_root),
        "train_tokens": train_tokens,
        "validation_tokens": validation_tokens,
        "train_sha256": train_digest,
        "validation_sha256": validation_digest,
        "next_step": (
            "Training may use this manifest after review."
            if status == "approved"
            else "Review source/license and sample content, then rerun with --approval APPROVE."
        ),
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
