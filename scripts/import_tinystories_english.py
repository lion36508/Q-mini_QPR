#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download and prepare the pinned TinyStoriesV2 GPT-4 English corpus for QZ1.

This importer is intentionally opt-in. It verifies both upstream file hashes,
stores source files in the user's dataset folder, builds the QZ1 raw-byte token streams in the separate training workspace,
and creates a pending_review manifest by default. An explicit --approval
APPROVE is available only after manual review; this importer never starts training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_qz1_english_pretraining import (  # noqa: E402
    _atomic_json,
    _collect,
    _write_token_stream,
)

DATASET_ID = "roneneldan/TinyStories"
DATASET_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
DATASET_LICENSE = "CDLA-Sharing-1.0"
TRAIN_FILENAME = "TinyStoriesV2-GPT4-train.txt"
VALIDATION_FILENAME = "TinyStoriesV2-GPT4-valid.txt"
EXPECTED_SHA256 = {
    TRAIN_FILENAME: "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443",
    VALIDATION_FILENAME: "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_real_directory(path: Path, label: str) -> Path:
    if path.exists() and (path.is_symlink() or not path.is_dir()):
        raise ValueError(f"{label} must be a real directory, not a symlink/file: {path}")
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"{label} cannot be a symlink: {path}")
    return path.resolve()


def _verify_source_file(path: Path, filename: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"dataset source file is missing or unsafe: {path}")
    digest = _sha256(path)
    expected = EXPECTED_SHA256[filename]
    if digest != expected:
        raise ValueError(
            f"{filename} SHA-256 mismatch: expected {expected}, received {digest}. "
            "Do not train from a changed or partially downloaded file."
        )
    if path.stat().st_size < 513:
        raise ValueError(f"{filename} is unexpectedly small")
    return digest


def _download_file(dataset_dir: Path, split: str, filename: str) -> Path:
    split_dir = _ensure_real_directory(dataset_dir / split, f"{split} source directory")
    # The training corpus builder reads all .txt files under each split. Refuse
    # unrelated text files rather than silently mixing additional corpora.
    existing_text = [item for item in split_dir.glob("*.txt") if item.is_file()]
    target = split_dir / filename
    if existing_text and (len(existing_text) != 1 or existing_text[0] != target):
        raise FileExistsError(
            f"{split_dir} already contains other .txt data; move it elsewhere "
            "instead of silently mixing corpora."
        )
    if target.exists():
        _verify_source_file(target, filename)
        return target

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional downloader first: pip install 'huggingface_hub>=0.24'"
        ) from exc

    downloaded = Path(hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        filename=filename,
        revision=DATASET_REVISION,
        local_dir=str(split_dir),
    ))
    resolved = downloaded.resolve()
    try:
        resolved.relative_to(split_dir.resolve())
    except ValueError as exc:
        raise ValueError("downloaded dataset file escaped its Drive dataset directory") from exc
    _verify_source_file(resolved, filename)
    return resolved


def _existing_preparation(output_dir: Path, train_digest: str, validation_digest: str) -> dict[str, object] | None:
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
    expected_sources = {
        "train": train_digest,
        "validation": validation_digest,
    }
    for split, digest in expected_sources.items():
        rows = manifest.get(f"{split}_sources")
        if (
            not isinstance(rows, list)
            or len(rows) != 1
            or not isinstance(rows[0], dict)
            or rows[0].get("sha256") != digest
        ):
            raise ValueError("existing prepared dataset belongs to different source files")
        filename = manifest.get(f"{split}_file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("existing prepared dataset has an unsafe token filename")
        token_path = output_dir / filename
        expected_token_hash = manifest.get(f"{split}_sha256")
        if (
            token_path.is_symlink()
            or not token_path.is_file()
            or not isinstance(expected_token_hash, str)
            or _sha256(token_path) != expected_token_hash
            or token_path.stat().st_size != manifest.get(f"{split}_tokens")
        ):
            raise ValueError("existing prepared token stream failed integrity verification")
    if (
        manifest.get("source") != f"https://huggingface.co/datasets/{DATASET_ID}"
        or manifest.get("license") != DATASET_LICENSE
        or manifest.get("revision") != DATASET_REVISION
        or manifest.get("format") != "qz1-byte-pretraining-manifest-v1"
    ):
        raise ValueError("existing pretraining manifest has different dataset provenance")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--approval", choices=("pending", "APPROVE"), default="pending",
        help="APPROVE only after manually checking the dataset license, source and samples",
    )
    args = parser.parse_args()

    training_dir = args.training_dir.expanduser().resolve()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    if training_dir == dataset_dir or training_dir in dataset_dir.parents or dataset_dir in training_dir.parents:
        raise ValueError("dataset source and training workspace directories must be separate")
    train_source = _download_file(dataset_dir, "train", TRAIN_FILENAME)
    validation_source = _download_file(dataset_dir, "validation", VALIDATION_FILENAME)
    train_digest = _verify_source_file(train_source, TRAIN_FILENAME)
    validation_digest = _verify_source_file(validation_source, VALIDATION_FILENAME)

    output_dir = _ensure_real_directory(
        training_dir / "data" / "english_pretraining", "pretraining output directory"
    )
    existing = _existing_preparation(output_dir, train_digest, validation_digest)
    if existing is not None:
        changed = False
        if args.approval == "APPROVE" and existing.get("status") != "approved":
            existing["status"] = "approved"
            existing["approval_note"] = (
                "Explicitly approved by the caller after manual review of source, "
                "license, terms, samples, provenance and train/validation split."
            )
            changed = True
        if existing.get("token_unit") is None:
            if "raw byte" not in str(existing.get("encoding", "")).lower():
                raise ValueError("existing TinyStories manifest does not declare raw UTF-8 bytes")
            existing["token_unit"] = "utf8_byte"
            changed = True
        if changed:
            _atomic_json(output_dir / "pretraining_manifest.json", existing)
        print(json.dumps({
            "status": existing.get("status"),
            "source": existing.get("source"),
            "license": existing.get("license"),
            "revision": existing.get("revision"),
            "train_bytes": existing.get("train_tokens"),
            "validation_bytes": existing.get("validation_tokens"),
            "output_dir": str(output_dir),
            "action": (
                "approved_existing_preparation_without_overwriting_data"
                if args.approval == "APPROVE"
                else "verified_existing_preparation_no_overwrite"
            ),
        }, indent=2, sort_keys=True))
        return 0

    train_files = _collect(train_source.parent)
    validation_files = _collect(validation_source.parent)
    if train_files != [train_source] or validation_files != [validation_source]:
        raise ValueError("source split contains unexpected text files")
    train_bytes, train_stream_hash, train_records = _write_token_stream(
        train_files, output_dir / "train.bin", source_root=train_source.parent
    )
    validation_bytes, validation_stream_hash, validation_records = _write_token_stream(
        validation_files,
        output_dir / "validation.bin",
        source_root=validation_source.parent,
    )
    if {row["sha256"] for row in train_records} & {row["sha256"] for row in validation_records}:
        raise ValueError("training and validation source files must be distinct")

    manifest = {
        "format": "qz1-byte-pretraining-manifest-v1",
        "status": "approved" if args.approval == "APPROVE" else "pending_review",
        "source": f"https://huggingface.co/datasets/{DATASET_ID}",
        "license": DATASET_LICENSE,
        "revision": DATASET_REVISION,
        "encoding": "UTF-8 raw byte IDs 0..255; one model token per UTF-8 byte; no BPE",
        "token_unit": "utf8_byte",
        "vocab_size": 272,
        "train_file": "train.bin",
        "train_tokens": train_bytes,
        "train_sha256": train_stream_hash,
        "train_sources": train_records,
        "validation_file": "validation.bin",
        "validation_tokens": validation_bytes,
        "validation_sha256": validation_stream_hash,
        "created_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "approval_note": (
            "Explicitly approved by caller after review."
            if args.approval == "APPROVE"
            else "Pending manual review. TinyStoriesV2 GPT-4-only contains synthetic "
            "short stories and declares CDLA-Sharing-1.0. Review license, source, "
            "samples, data-use terms and split hashes before explicit approval."
        ),
    }
    _atomic_json(output_dir / "pretraining_manifest.json", manifest)
    print(json.dumps({
        "status": manifest["status"],
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "train_bytes": train_bytes,
        "validation_bytes": validation_bytes,
        "train_source_sha256": train_digest,
        "validation_source_sha256": validation_digest,
        "train_stream_sha256": train_stream_hash,
        "validation_stream_sha256": validation_stream_hash,
        "output_dir": str(output_dir),
        "action": "prepared",
    }, indent=2, sort_keys=True))
    if manifest["status"] != "approved":
        print("Inspect source files and samples, review the license, then rerun with --approval APPROVE.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
