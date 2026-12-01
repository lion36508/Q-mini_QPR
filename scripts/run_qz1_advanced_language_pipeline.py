#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Resumable Stage-0 English pretraining + Stage-1 conversation pipeline (CUDA preferred, CPU fallback).

This launcher never downloads or approves datasets. It requires an explicitly
approved pretraining manifest and an approved, SHA-256-pinned English OASST1
manifest. It resumes an in-progress stage, promotes a completed best checkpoint
with the existing transactional promoter, then continues to the next stage.
The active model package remains the one existing Drive package.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from qz1.advanced_brain_40m import QZ1AdvancedBrain40M, load_qz1_advanced_package
from qz1.package_integrity import sha256_file, verify_package_integrity
from qz1_training.workspace import verify_workspace_binding


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} is missing or is a symlink: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _safe_workspace_file(root: Path, relative: object, label: str) -> Path:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"{label} root must be an existing real directory")
    root = root.resolve()
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError(f"{label} path must be a non-empty relative path")
    candidate_name = Path(relative)
    if candidate_name.is_absolute() or ".." in candidate_name.parts:
        raise ValueError(f"{label} path must be a safe relative path inside the training workspace")
    candidate = root / candidate_name
    current = candidate
    while current != root and root in current.parents:
        if current.is_symlink():
            raise ValueError(f"{label} path cannot contain symlinks")
        current = current.parent
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} path escapes the training workspace") from exc
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _approved_pretraining_data(training_dir: Path) -> dict[str, object]:
    data_dir = training_dir / "data" / "english_pretraining"
    if data_dir.is_symlink() or not data_dir.is_dir():
        raise ValueError("English pretraining data directory must be a real existing directory")
    manifest = _read_json(data_dir / "pretraining_manifest.json", "English pretraining manifest")
    for field in ("source", "license", "revision"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"pretraining manifest requires an exact {field}")
    if (
        manifest.get("format") != "qz1-byte-pretraining-manifest-v1"
        or manifest.get("status") != "approved"
    ):
        raise ValueError(
            "English pretraining manifest is not approved. Review the source, license "
            "and samples, then prepare it with --approval APPROVE."
        )
    source_hashes: dict[str, set[str]] = {}
    for prefix in ("train", "validation"):
        rows = manifest.get(f"{prefix}_sources")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"pretraining manifest requires non-empty {prefix}_sources provenance")
        hashes = set()
        for index, row in enumerate(rows):
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("relative_name"), str)
                or not row["relative_name"].strip()
                or not isinstance(row.get("sha256"), str)
                or len(row["sha256"]) != 64
                or any(character not in "0123456789abcdef" for character in row["sha256"].lower())
            ):
                raise ValueError(f"pretraining {prefix}_sources[{index}] is malformed")
            hashes.add(row["sha256"].lower())
        if len(hashes) != len(rows):
            raise ValueError(f"pretraining {prefix} source list contains duplicate files")
        source_hashes[prefix] = hashes
    if source_hashes["train"] & source_hashes["validation"]:
        raise ValueError("pretraining source files overlap between train and validation")
    files = {}
    for prefix, expected_name in (("train", "train.bin"), ("validation", "validation.bin")):
        if manifest.get(f"{prefix}_file") != expected_name:
            raise ValueError(f"pretraining {prefix} file name is not the allow-listed value")
        path = _safe_workspace_file(data_dir, expected_name, f"pretraining {prefix}")
        digest = manifest.get(f"{prefix}_sha256")
        token_count = manifest.get(f"{prefix}_tokens")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest.lower())
            or sha256_file(path) != digest.lower()
        ):
            raise ValueError(f"pretraining {prefix} file SHA-256 mismatch")
        if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count != path.stat().st_size:
            raise ValueError(f"pretraining {prefix} byte count does not match its manifest")
        if token_count < 513:
            raise ValueError(f"pretraining {prefix} stream is too short")
        files[prefix] = str(path)
    return {
        "source": manifest["source"],
        "license": manifest["license"],
        "revision": manifest["revision"],
        "train_file": files["train"],
        "validation_file": files["validation"],
    }


def _approved_conversation_data(training_dir: Path) -> dict[str, object]:
    data_dir = training_dir / "data"
    if data_dir.is_symlink() or not data_dir.is_dir():
        raise ValueError("conversation data directory must be a real existing directory")
    manifest = _read_json(data_dir / "dataset_manifest.json", "conversation dataset manifest")
    if (
        manifest.get("format") != "qz1-dataset-manifest-v1"
        or manifest.get("status") != "approved"
        or not isinstance(manifest.get("datasets"), list)
    ):
        raise ValueError(
            "English conversation dataset manifest is not approved. Import OASST1, "
            "review oasst1_import_report.json, then explicitly rerun the importer with --approve."
        )
    selected = {}
    selected_entries = {}
    for filename, split in (
        ("oasst1-en-train.jsonl", "train"),
        ("oasst1-en-validation.jsonl", "validation"),
    ):
        matches = [
            entry for entry in manifest["datasets"]
            if isinstance(entry, dict) and entry.get("file") == filename
        ]
        if len(matches) != 1:
            raise ValueError(f"manifest must contain exactly one entry for {filename}")
        entry = matches[0]
        if entry.get("split") != split:
            raise ValueError(f"{filename} must be declared as split={split!r}")
        for field in ("source", "license", "version", "sha256"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"{filename} is missing manifest {field}")
        path = _safe_workspace_file(data_dir, filename, "OASST1 conversation")
        if sha256_file(path) != entry["sha256"].lower():
            raise ValueError(f"{filename} SHA-256 does not match the approved manifest")
        selected[split] = str(path)
        selected_entries[split] = entry
    if (
        selected_entries["train"]["source"] != selected_entries["validation"]["source"]
        or selected_entries["train"]["license"] != selected_entries["validation"]["license"]
        or selected_entries["train"]["version"] != selected_entries["validation"]["version"]
    ):
        raise ValueError("conversation train/validation provenance and pinned dataset revision must match")
    if sha256_file(Path(selected["train"])) == sha256_file(Path(selected["validation"])):
        raise ValueError("conversation train and validation files are identical")
    return selected


def _load_model_manifest(model_dir: Path) -> dict[str, Any]:
    integrity = verify_package_integrity(model_dir)
    if integrity.get("status") != "verified":
        raise ValueError("advanced model package failed SHA-256 verification")
    manifest = _read_json(model_dir / "manifest.json", "model package manifest")
    integration = manifest.get("advanced_integration")
    if (
        not isinstance(integration, dict)
        or integration.get("architecture") != QZ1AdvancedBrain40M.ARCHITECTURE
    ):
        raise ValueError("Drive package is not the supported QZ1 Advanced Brain v2 architecture")
    return manifest


def _promoted_stages(manifest: dict[str, Any]) -> set[str]:
    integration = manifest["advanced_integration"]
    history = integration.get("training_history", [])
    if not isinstance(history, list) or any(not isinstance(row, dict) for row in history):
        raise ValueError("advanced model training history is malformed")
    stages = set()
    for row in history:
        stage = row.get("stage")
        step = row.get("step")
        if (
            stage in ("pretrain", "conversation")
            and not isinstance(step, bool)
            and isinstance(step, int)
            and step > 0
        ):
            stages.add(stage)
    if "conversation" in stages and "pretrain" not in stages:
        raise ValueError(
            "model history shows conversation training without its required Stage-0 pretraining promotion"
        )
    return stages


def _verify_completed_stage(training_dir: Path, stage: str) -> dict[str, Any]:
    status_path = training_dir / f"advanced_{stage}_status.json"
    status = _read_json(status_path, f"{stage} stage status")
    if (
        status.get("format") != "qz1-advanced-language-status-v1"
        or status.get("stage") != stage
        or status.get("status") != "completed"
    ):
        raise ValueError(f"{stage} stage has not completed its requested optimizer steps")
    relative = status.get("best_checkpoint")
    checkpoint = _safe_workspace_file(
        training_dir, relative, f"{stage} best checkpoint"
    )
    digest = status.get("best_checkpoint_sha256")
    if not isinstance(digest, str) or sha256_file(checkpoint) != digest:
        raise ValueError(f"{stage} best checkpoint SHA-256 mismatch")
    metric = status.get("best_validation_loss")
    if (
        isinstance(metric, bool)
        or not isinstance(metric, (int, float))
        or not math.isfinite(float(metric))
        or float(metric) < 0
    ):
        raise ValueError(f"{stage} best validation loss is missing or invalid")
    return status


def _stage_paths(training_dir: Path, stage: str) -> tuple[Path, Path]:
    checkpoint_dir = training_dir / "checkpoints" / "advanced"
    return (
        checkpoint_dir / f"{stage}-latest.pt",
        training_dir / f"advanced_{stage}_status.json",
    )


def _run_stage(
    *,
    stage: str,
    steps: int,
    model_dir: Path,
    training_dir: Path,
    device: str,
    precision: str,
    optimizer: str,
    batch_size: int,
    sequence_length: int,
    chunk_size: int,
    seed: int,
) -> dict[str, object]:
    manifest = _load_model_manifest(model_dir)
    if stage in _promoted_stages(manifest):
        print(f"[{stage}] already promoted into the active Drive model; skipping", flush=True)
        return {"stage": stage, "status": "already_promoted"}

    latest_path, status_path = _stage_paths(training_dir, stage)
    resume = status_path.exists()
    if resume:
        status = _read_json(status_path, f"{stage} resume status")
        if status.get("status") == "completed":
            _verify_completed_stage(training_dir, stage)
            print(f"[{stage}] completed checkpoint exists; promoting without retraining", flush=True)
        elif status.get("status") != "training_in_progress":
            raise ValueError(f"{stage} status is not resumable: {status.get('status')!r}")
        else:
            if not latest_path.is_file() or latest_path.is_symlink():
                raise FileNotFoundError(f"{stage} status exists but latest checkpoint is missing")
            saved_step = status.get("step")
            if (
                isinstance(saved_step, bool)
                or not isinstance(saved_step, int)
                or saved_step <= 0
            ):
                raise ValueError(f"{stage} resume status has an invalid step cursor")
            if saved_step >= steps:
                raise ValueError(
                    f"{stage} already reached step {saved_step} but is not marked completed; "
                    "increase the absolute target step or inspect its latest validation/checkpoint status"
                )
    elif latest_path.exists():
        raise FileExistsError(
            f"{stage} latest checkpoint exists without status; inspect/restore it manually"
        )

    if not resume or _read_json(status_path, f"{stage} status").get("status") != "completed":
        command = [
            sys.executable,
            str(ROOT / "scripts" / "train_qz1_advanced_language.py"),
            "--model-package", str(model_dir),
            "--training-dir", str(training_dir),
            "--stage", stage,
            "--device", device,
            "--precision", precision,
            "--optimizer", optimizer,
            "--steps", str(steps),
            "--batch-size", str(batch_size),
            "--sequence-length", str(sequence_length),
            "--chunk-size", str(chunk_size),
            "--seed", str(seed),
        ]
        if resume:
            command.append("--resume")
        subprocess.run(command, cwd=ROOT, check=True)

    _verify_completed_stage(training_dir, stage)
    promote = [
        sys.executable,
        str(ROOT / "scripts" / "promote_qz1_advanced_checkpoint.py"),
        "--model-package", str(model_dir),
        "--training-dir", str(training_dir),
        "--stage", stage,
    ]
    subprocess.run(promote, cwd=ROOT, check=True)
    verified_model = load_qz1_advanced_package(str(model_dir), device="cpu")
    if any(not bool(torch.isfinite(parameter).all()) for parameter in verified_model.parameters()):
        raise FloatingPointError(f"{stage} promoted model contains NaN or Inf")
    updated = _load_model_manifest(model_dir)
    if stage not in _promoted_stages(updated):
        raise RuntimeError(f"{stage} promotion did not update the active model history")
    print(f"[{stage}] promoted and reloaded successfully on CPU", flush=True)
    return {
        "stage": stage,
        "status": "promoted",
        "best_validation_loss": json.loads(status_path.read_text(encoding="utf-8"))["best_validation_loss"],
    }


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError("device must be auto, cuda or cpu; TPU requires a separate torch_xla backend")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--optimizer", choices=("muon5sym", "adamw"), default="muon5sym")
    parser.add_argument("--stage0-steps", type=int, default=100_000)
    parser.add_argument("--stage1-steps", type=int, default=5_000)
    parser.add_argument("--stage0-batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    for name in ("stage0_steps", "stage1_steps", "stage0_batch_size", "sequence_length", "chunk_size"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if args.chunk_size < 2 or args.sequence_length < 2:
        raise ValueError("sequence_length and chunk_size must be at least 2")
    if args.stage0_batch_size <= 0:
        raise ValueError("stage0_batch_size must be positive")

    selected_device = _select_device(args.device).type
    print(f"Neural training device: {selected_device}", flush=True)

    model_dir = args.model_package.expanduser().resolve()
    training_dir = args.training_dir.expanduser().resolve()
    if model_dir.is_symlink() or not model_dir.is_dir():
        raise ValueError("model package must be an existing real directory")
    if training_dir.is_symlink() or not training_dir.is_dir():
        raise ValueError("training workspace must be an existing real directory")
    verify_workspace_binding(training_dir, model_dir)
    manifest = _load_model_manifest(model_dir)
    promoted = _promoted_stages(manifest)

    results = []
    if "pretrain" not in promoted:
        _approved_pretraining_data(training_dir)
        results.append(_run_stage(
            stage="pretrain",
            steps=args.stage0_steps,
            model_dir=model_dir,
            training_dir=training_dir,
            device=selected_device,
            precision=args.precision,
            optimizer=args.optimizer,
            batch_size=args.stage0_batch_size,
            sequence_length=args.sequence_length,
            chunk_size=args.chunk_size,
            seed=args.seed,
        ))
        manifest = _load_model_manifest(model_dir)
        promoted = _promoted_stages(manifest)
    if "conversation" not in promoted:
        _approved_conversation_data(training_dir)
        results.append(_run_stage(
            stage="conversation",
            steps=args.stage1_steps,
            model_dir=model_dir,
            training_dir=training_dir,
            device=selected_device,
            precision=args.precision,
            optimizer=args.optimizer,
            batch_size=1,
            sequence_length=args.sequence_length,
            chunk_size=args.chunk_size,
            seed=args.seed + 1,
        ))
    final = _load_model_manifest(model_dir)
    history = final["advanced_integration"].get("training_history", [])
    print(json.dumps({
        "status": "completed",
        "model_package": str(model_dir),
        "training_dir": str(training_dir),
        "device": selected_device,
        "results": results,
        "promoted_stages": _promoted_stages(final),
        "parameter_count": final["advanced_integration"].get("advanced_parameter_count"),
        "training_history_entries": len(history) if isinstance(history, list) else None,
        "model_package_unchanged_identity": final.get("package_name"),
    }, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
