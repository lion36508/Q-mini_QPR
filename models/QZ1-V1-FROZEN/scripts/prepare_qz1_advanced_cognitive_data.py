#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify, stage and review-gate QZ1 Stage-2 Exact-ALU cognitive trace JSONL.

Each record is independently executed by the exact Fraction/Python oracle and
QZ1 ExactScratchpad before it is eligible for Stage-2 training. This utility
uses only the standard library and the pure-Python QZ1 verifier; it does not
install or require PyTorch.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qz1_training.alu_traces import read_verified_cognitive_jsonl  # noqa: E402
from qz1_training.cognitive_audit import sha256_file  # noqa: E402


TRAIN_NAME = "qz1-cognitive-train.jsonl"
VALIDATION_NAME = "qz1-cognitive-validation.jsonl"
MANIFEST_NAME = "cognitive_dataset_manifest.json"


def _verify_trace_file(path: Path, *, label: str) -> tuple[int, int, set[str]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} input must be a regular non-symlink JSONL file")
    # read_verified_cognitive_jsonl applies strict schema checks, validates
    # token positions/register indexes and independently runs the Exact ALU.
    traces = list(read_verified_cognitive_jsonl(
        str(path), vocab_size=272, register_count=32, max_tokens=32_768
    ))
    if not traces:
        raise ValueError(f"{label} cognitive trace file is empty")
    if len(traces) < (2 if label == "training" else 1):
        raise ValueError(
            f"{label} cognitive split requires "
            f"{2 if label == 'training' else 1} verified traces"
        )
    if not all(trace.alu_events for trace in traces):
        raise ValueError(f"every {label} trace must contain at least one verified CALL_ALU")
    if not all(
        any(event.position < len(trace.input_ids) - 1 for event in trace.alu_events)
        for trace in traces
    ):
        raise ValueError(
            f"every {label} trace must contain at least one verified CALL_ALU "
            "followed by a future token for the planner prediction target"
        )
    fingerprints = [trace.fingerprint for trace in traces]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError(f"{label} cognitive split contains duplicate traces")
    return len(traces), sum(len(trace.alu_events) for trace in traces), set(fingerprints)


def _atomic_copy(source: Path, target: Path) -> str:
    descriptor, temporary = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as output, source.open("rb") as input_handle:
            shutil.copyfileobj(input_handle, output, length=1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return sha256_file(target)


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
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
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Exact corpus name and source URL")
    parser.add_argument("--license", required=True, help="Exact license identifier / terms")
    parser.add_argument("--revision", required=True, help="Immutable corpus revision")
    parser.add_argument(
        "--approval", choices=("pending", "APPROVE"), default="pending",
        help="APPROVE only after manually reviewing data rights, privacy and examples",
    )
    args = parser.parse_args()

    for field in ("source", "license", "revision"):
        value = getattr(args, field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty exact provenance string")

    train_link = args.train_jsonl.expanduser()
    validation_link = args.validation_jsonl.expanduser()
    workspace_link = args.training_dir.expanduser()
    if train_link.is_symlink() or validation_link.is_symlink() or workspace_link.is_symlink():
        raise ValueError("input files and training workspace root cannot be symlinks")
    train = train_link.resolve(strict=True)
    validation = validation_link.resolve(strict=True)
    workspace = workspace_link.resolve()
    if train == validation:
        raise ValueError("cognitive train and validation files must be distinct")
    if not workspace.is_dir():
        raise FileNotFoundError(f"training workspace does not exist: {workspace}")
    data_link = workspace / "data"
    if data_link.is_symlink() or not data_link.is_dir():
        raise ValueError("training workspace data directory must be a real directory")
    data_dir = data_link.resolve()
    for source_path in (train, validation):
        if source_path == data_dir or data_dir in source_path.parents:
            raise ValueError("cognitive source JSONL files must be outside workspace/data")

    train_count, train_events, train_fingerprints = _verify_trace_file(
        train, label="training"
    )
    validation_count, validation_events, validation_fingerprints = _verify_trace_file(
        validation, label="validation"
    )
    overlap = train_fingerprints & validation_fingerprints
    if overlap:
        raise ValueError("cognitive train and validation traces overlap")

    train_digest = sha256_file(train)
    validation_digest = sha256_file(validation)
    if train_digest == validation_digest:
        raise ValueError("cognitive train and validation files must have different SHA-256 hashes")

    manifest_path = data_dir / MANIFEST_NAME
    if manifest_path.is_symlink():
        raise ValueError("cognitive dataset manifest cannot be a symlink")
    expected_entries = {
        "cognitive_train": (TRAIN_NAME, train_digest),
        "cognitive_validation": (VALIDATION_NAME, validation_digest),
    }
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = manifest.get("datasets") if isinstance(manifest, dict) else None
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != "qz1-cognitive-dataset-manifest-v1"
            or not isinstance(entries, list)
            or len(entries) != 2
            or manifest.get("source") != args.source
            or manifest.get("license") != args.license
            or manifest.get("revision") != args.revision
        ):
            raise ValueError("existing cognitive manifest belongs to different data/provenance")
        for split, (filename, digest) in expected_entries.items():
            rows = [
                item for item in entries
                if isinstance(item, dict) and item.get("split") == split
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
                or sha256_file(target) != digest
            ):
                raise ValueError("existing cognitive files/manifest do not match these inputs")
        if args.approval == "APPROVE" and manifest.get("status") != "approved":
            manifest["status"] = "approved"
            manifest["approval_note"] = "Explicitly approved after manual review by the caller."
            _atomic_json(manifest_path, manifest)
        print(json.dumps({
            "status": manifest.get("status"),
            "train_traces": train_count,
            "validation_traces": validation_count,
            "verified_train_alu_calls": train_events,
            "verified_validation_alu_calls": validation_events,
            "manifest": str(manifest_path),
            "action": "approved_existing_data_without_overwriting"
            if args.approval == "APPROVE"
            else "verified_existing_data_no_overwrite",
        }, indent=2, sort_keys=True))
        return 0

    targets = {
        TRAIN_NAME: data_dir / TRAIN_NAME,
        VALIDATION_NAME: data_dir / VALIDATION_NAME,
    }
    for target in targets.values():
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"refusing to overwrite existing cognitive data file: {target}")

    created: list[Path] = []
    try:
        staged_train_hash = _atomic_copy(train, targets[TRAIN_NAME])
        created.append(targets[TRAIN_NAME])
        staged_validation_hash = _atomic_copy(validation, targets[VALIDATION_NAME])
        created.append(targets[VALIDATION_NAME])
        if staged_train_hash != train_digest or staged_validation_hash != validation_digest:
            raise RuntimeError("staged cognitive JSONL SHA-256 mismatch")
        status = "approved" if args.approval == "APPROVE" else "pending_review"
        common = {
            "source": args.source,
            "license": args.license,
            "version": args.revision,
        }
        manifest = {
            "format": "qz1-cognitive-dataset-manifest-v1",
            "status": status,
            **common,
            "revision": args.revision,
            "vocab_size": 272,
            "register_count": 32,
            "verification": "ExactScratchpad plus independent Python int/Fraction oracle",
            "datasets": [
                {
                    "file": TRAIN_NAME,
                    **common,
                    "split": "cognitive_train",
                    "sha256": train_digest,
                    "verified_traces": train_count,
                    "verified_alu_calls": train_events,
                },
                {
                    "file": VALIDATION_NAME,
                    **common,
                    "split": "cognitive_validation",
                    "sha256": validation_digest,
                    "verified_traces": validation_count,
                    "verified_alu_calls": validation_events,
                },
            ],
            "approval_note": (
                "Explicitly approved after manual source/license/privacy review."
                if status == "approved"
                else "Pending manual source, license, privacy, and sample-content review."
            ),
            "automatic_pii_or_safety_filtering": False,
        }
        _atomic_json(manifest_path, manifest)
        created.append(manifest_path)
    except BaseException:
        for target in created:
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
        "train_traces": train_count,
        "validation_traces": validation_count,
        "verified_train_alu_calls": train_events,
        "verified_validation_alu_calls": validation_events,
        "train_sha256": train_digest,
        "validation_sha256": validation_digest,
        "manifest": str(manifest_path),
        "note": (
            "Review the source/license, privacy/PII, and examples before approval."
            if status == "pending_review"
            else "The input samples passed exact ALU verification and were explicitly approved."
        ),
    }, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
