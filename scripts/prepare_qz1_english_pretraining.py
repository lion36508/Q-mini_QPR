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
    output_root = args.output_dir.expanduser().resolve()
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
    train_output = output_root / "train.bin"
    validation_output = output_root / "validation.bin"
    train_tokens, train_digest, train_records = _write_token_stream(
        train_files, train_output, source_root=train_root
    )
    validation_tokens, validation_digest, validation_records = _write_token_stream(
        validation_files, validation_output, source_root=validation_root
    )
    if len({item["sha256"] for item in train_records}) != len(train_records):
        raise ValueError("duplicate source files found inside the training split")
    if len({item["sha256"] for item in validation_records}) != len(validation_records):
        raise ValueError("duplicate source files found inside the validation split")
    if train_tokens < 513 or validation_tokens < 513:
        raise ValueError("both token streams must contain at least 513 UTF-8 bytes")
    train_hashes = {item["sha256"] for item in train_records}
    validation_hashes = {item["sha256"] for item in validation_records}
    if train_hashes.intersection(validation_hashes):
        raise ValueError("identical source text files appear in both train and validation splits")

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
    _atomic_json(output_root / "pretraining_manifest.json", manifest)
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
