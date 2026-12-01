#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only supervised Stage-2 training for verified QZ1 cognitive/ALU traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from qz1_training.alu_traces import read_verified_cognitive_jsonl
from qz1_training.checkpoints import export_model_weights, sha256_file
from qz1_training.cognitive import QZ1CognitiveTraceTrainer
from qz1_training.inference import load_trained_qz1_model
from qz1_training.workspace import verify_workspace_binding


def resolve_trace_dataset(
    training_dir: Path,
    relative_name: str,
    *,
    expected_split: str,
) -> tuple[Path, str]:
    """Resolve an approved manifest-listed trace file inside workspace/data."""
    data_root = (training_dir / "data").resolve()
    requested_source = data_root / relative_name
    current = requested_source
    while current != data_root and data_root in current.parents:
        if current.is_symlink():
            raise ValueError("cognitive trace dataset paths cannot contain symlinks")
        current = current.parent
    source = requested_source.resolve()
    try:
        source.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("cognitive trace JSONL must remain inside training workspace data/") from exc
    if source.is_symlink() or not source.is_file():
        raise FileNotFoundError(source)
    manifest_path = data_root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "qz1-dataset-manifest-v1"
        or manifest.get("status") != "approved"
        or not isinstance(manifest.get("datasets"), list)
    ):
        raise ValueError("training workspace dataset manifest must be approved")
    entries = [
        entry for entry in manifest["datasets"]
        if isinstance(entry, dict) and entry.get("file") == relative_name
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
    if entry["sha256"].lower() != digest:
        raise ValueError(f"cognitive trace SHA-256 mismatch for {relative_name}")
    return source, digest


def _read_traces(path: Path, *, vocab_size: int, register_count: int, max_tokens: int):
    traces = list(read_verified_cognitive_jsonl(
        str(path),
        vocab_size=vocab_size,
        register_count=register_count,
        max_tokens=max_tokens,
    ))
    if not traces:
        raise ValueError(f"{path} contains no verified cognitive traces")
    fingerprints = [trace.fingerprint for trace in traces]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError(f"{path} contains duplicate cognitive traces")
    return traces, set(fingerprints)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _evaluate(trainer: QZ1CognitiveTraceTrainer, traces):
    totals: dict[str, int] = {}
    for trace in traces:
        result = trainer.evaluate_trace(trace)
        for name in ("action", "opcode", "src1", "src2", "dst"):
            totals[f"{name}_correct"] = totals.get(f"{name}_correct", 0) + int(result[f"{name}_correct"])
            totals[f"{name}_count"] = totals.get(f"{name}_count", 0) + int(result[f"{name}_count"])
    metrics = {}
    all_correct = 0
    all_count = 0
    for name in ("action", "opcode", "src1", "src2", "dst"):
        correct = totals.get(f"{name}_correct", 0)
        count = totals.get(f"{name}_count", 0)
        metrics[f"{name}_accuracy"] = correct / count if count else None
        metrics[f"{name}_correct"] = correct
        metrics[f"{name}_count"] = count
        all_correct += correct
        all_count += count
    if all_count == 0:
        raise ValueError("validation traces contain no supervised controller targets")
    metrics["macro_field_accuracy"] = all_correct / all_count
    metrics["verified_validation_traces"] = len(traces)
    return metrics


def _write_validation_record(path: Path, record: dict) -> None:
    """Atomically upsert an epoch report so interrupted resumes do not duplicate it."""
    records = {}
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    previous = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid Stage-2 validation record"
                    ) from exc
                epoch = previous.get("epoch") if isinstance(previous, dict) else None
                if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
                    raise ValueError(f"{path}:{line_number}: invalid validation epoch")
                records[epoch] = previous
    epoch = record.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise ValueError("Stage-2 validation record needs a positive epoch")
    records[epoch] = record
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for key in sorted(records):
                handle.write(json.dumps(records[key], sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Train QZ1 Stage-2 cognitive action and exact ALU heads on CPU."
    )
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--max-trace-tokens", type=int, default=32768)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--language-loss-weight", type=float, default=0.0)
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--train-backbone", action="store_true")
    parser.add_argument("--overwrite-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    for name, value in (
        ("epochs", args.epochs),
        ("save_every", args.save_every),
        ("max_trace_tokens", args.max_trace_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if args.max_steps is not None and (
        isinstance(args.max_steps, bool) or not isinstance(args.max_steps, int)
        or args.max_steps <= 0
    ):
        raise ValueError("max_steps must be a positive integer when provided")
    for name, value in (
        ("learning_rate", args.learning_rate),
        ("max_grad_norm", args.max_grad_norm),
        ("language_loss_weight", args.language_loss_weight),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite numeric")
    if args.learning_rate <= 0 or args.max_grad_norm <= 0 or args.language_loss_weight < 0:
        raise ValueError("learning_rate/max_grad_norm must be positive and language_loss_weight non-negative")
    if not isinstance(args.train_backbone, bool):
        raise TypeError("train_backbone must be boolean")

    model_package = args.model_package.expanduser().resolve()
    training_dir = args.training_dir.expanduser().resolve()
    binding = verify_workspace_binding(training_dir, model_package)
    if args.cpu_threads is None:
        config_path = training_dir / "training_config.json"
        train_config = json.loads(config_path.read_text(encoding="utf-8"))
        args.cpu_threads = train_config.get("cpu_threads", 1)
    if isinstance(args.cpu_threads, bool) or not isinstance(args.cpu_threads, int) or args.cpu_threads <= 0:
        raise ValueError("cpu_threads must be a positive integer")
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cpu")

    # Stage 2 may only start from a completed, held-out-validated Stage-1 model.
    model, tokenizer, base_metadata = load_trained_qz1_model(
        model_package, training_dir, prefer_best=True
    )
    if not base_metadata.get("trained") or not base_metadata.get("validated"):
        raise ValueError("Stage 2 requires a trained, held-out-validated Stage-1 base checkpoint")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise RuntimeError("Stage-2 model must be CPU-resident")

    train_path, train_sha = resolve_trace_dataset(
        training_dir, args.train_jsonl, expected_split="cognitive_train"
    )
    validation_path, validation_sha = resolve_trace_dataset(
        training_dir, args.validation_jsonl, expected_split="cognitive_validation"
    )
    if train_path == validation_path or train_sha == validation_sha:
        raise ValueError("cognitive training and validation traces must be distinct")
    train_traces, train_ids = _read_traces(
        train_path,
        vocab_size=model.config.vocab_size,
        register_count=model.config.register_count,
        max_tokens=args.max_trace_tokens,
    )
    validation_traces, validation_ids = _read_traces(
        validation_path,
        vocab_size=model.config.vocab_size,
        register_count=model.config.register_count,
        max_tokens=args.max_trace_tokens,
    )
    if train_ids & validation_ids:
        raise ValueError("cognitive train and validation traces overlap")
    if not any(trace.alu_events for trace in train_traces):
        raise ValueError("Stage-2 training set must contain independently verified ALU calls")
    if not any(trace.alu_events for trace in validation_traces):
        raise ValueError("Stage-2 validation set must contain independently verified ALU calls")

    dataset_fingerprint = hashlib.sha256(json.dumps({
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "max_trace_tokens": args.max_trace_tokens,
        "train_backbone": args.train_backbone,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "language_loss_weight": args.language_loss_weight,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    stage2_dir = training_dir / "stage2"
    if stage2_dir.is_symlink():
        raise ValueError("Stage-2 output directory cannot be a symlink")
    if stage2_dir.exists() and not stage2_dir.is_dir():
        raise NotADirectoryError(stage2_dir)
    stage2_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = stage2_dir / "checkpoints"
    if checkpoints.is_symlink():
        raise ValueError("Stage-2 checkpoints directory cannot be a symlink")
    reports = stage2_dir / "reports"
    if reports.is_symlink():
        raise ValueError("Stage-2 reports directory cannot be a symlink")
    if reports.exists() and not reports.is_dir():
        raise NotADirectoryError(reports)
    checkpoints.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    status_path = stage2_dir / "training_status.json"
    latest_checkpoint = checkpoints / "latest_checkpoint.pt"
    latest_weights = checkpoints / "latest_model_weights.pt"
    best_weights = checkpoints / "best_model_weights.pt"
    validation_log = reports / "validation.jsonl"
    if status_path.is_symlink() or validation_log.is_symlink():
        raise ValueError("Stage-2 status and validation files cannot be symlinks")
    if any(path.is_symlink() for path in (
        latest_checkpoint, latest_weights, best_weights,
    )):
        raise ValueError("Stage-2 checkpoint and weight files cannot be symlinks")

    trainer = QZ1CognitiveTraceTrainer(
        model,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        language_loss_weight=args.language_loss_weight,
        train_backbone=args.train_backbone,
        tokenizer_fingerprint=tokenizer.fingerprint,
        dataset_fingerprint=dataset_fingerprint,
        device=device,
    )
    model_manifest_sha = binding["model_package_manifest_sha256"]
    base_weights_sha = base_metadata["checkpoint_sha256"]
    status = {
        "format": "qz1-stage2-training-status-v1",
        "status": "not_started",
        "model_package_manifest_sha256": model_manifest_sha,
        "stage1_base_weights_sha256": base_weights_sha,
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "train_traces": len(train_traces),
        "validation_traces": len(validation_traces),
        "device": "cpu",
        "precision": "float32",
        "cpu_threads": args.cpu_threads,
        "train_backbone": args.train_backbone,
    }
    cursor = {"epoch": 0, "trace_index": 0}
    best_accuracy = -1.0

    if status_path.is_file() and not args.overwrite_checkpoint:
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict) or existing.get("format") != "qz1-stage2-training-status-v1":
            raise ValueError("unsupported Stage-2 training status")
        for key, value in (
            ("model_package_manifest_sha256", model_manifest_sha),
            ("stage1_base_weights_sha256", base_weights_sha),
            ("tokenizer_fingerprint", tokenizer.fingerprint),
            ("dataset_fingerprint", dataset_fingerprint),
        ):
            if existing.get(key) != value:
                raise ValueError(f"Stage-2 resume {key} mismatch")
        status = existing
        if latest_checkpoint.is_file():
            digest = status.get("latest_checkpoint_sha256")
            if not isinstance(digest, str) or sha256_file(latest_checkpoint) != digest:
                raise ValueError("Stage-2 checkpoint SHA-256 mismatch")
            restored = trainer.load_checkpoint(latest_checkpoint)
            if restored is not None:
                cursor = restored
        elif status.get("global_step", 0) > 0:
            raise ValueError("Stage-2 status reports progress but checkpoint is missing")
        saved_best_accuracy = status.get("best_validation_accuracy")
        best_accuracy = (
            float(saved_best_accuracy)
            if isinstance(saved_best_accuracy, (int, float))
            and not isinstance(saved_best_accuracy, bool)
            and math.isfinite(float(saved_best_accuracy))
            else -1.0
        )
        if cursor["epoch"] > args.epochs:
            raise ValueError("Stage-2 checkpoint epoch cursor exceeds the configured epoch count")
        if cursor["epoch"] == args.epochs and cursor["trace_index"] != 0:
            raise ValueError("Stage-2 completed epoch cursor has a non-zero trace index")
        if cursor["epoch"] < args.epochs and cursor["trace_index"] > len(train_traces):
            raise ValueError("Stage-2 checkpoint trace cursor exceeds the training split")
    elif args.overwrite_checkpoint:
        for path in (
            latest_checkpoint, latest_weights, best_weights,
            validation_log,
        ):
            path.unlink(missing_ok=True)

    if args.max_steps is not None and trainer.step_count >= args.max_steps:
        raise ValueError(
            "Stage-2 checkpoint is already at or beyond max_steps; increase max_steps or resume without it"
        )

    print(json.dumps({
        "status": "stage2_started",
        "device": "cpu",
        "parameters": model.parameter_count(trainable_only=False),
        "stage1_step": base_metadata["step"],
        "train_traces": len(train_traces),
        "validation_traces": len(validation_traces),
        "resume_step": trainer.step_count,
        "resume_cursor": cursor,
        "dataset_fingerprint": dataset_fingerprint,
    }, indent=2), flush=True)

    def save_latest(next_cursor):
        digest = trainer.save_checkpoint(
            latest_checkpoint, data_cursor=next_cursor
        )
        weight_digest = export_model_weights(
            model, latest_weights, step=trainer.step_count,
            tokenizer_fingerprint=tokenizer.fingerprint,
        )
        status.update({
            "status": "training_in_progress",
            "global_step": trainer.step_count,
            "data_cursor": next_cursor,
            "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
            "latest_checkpoint_sha256": digest,
            "latest_model_weights": "checkpoints/latest_model_weights.pt",
            "latest_model_weights_sha256": weight_digest,
            "latest_model_weights_step": trainer.step_count,
        })
        _write_json_atomic(status_path, status)

    stop = False
    for epoch in range(cursor["epoch"], args.epochs):
        start_index = cursor["trace_index"] if epoch == cursor["epoch"] else 0
        for trace_index in range(start_index, len(train_traces)):
            metrics = trainer.train_trace(train_traces[trace_index])
            next_cursor = {"epoch": epoch, "trace_index": trace_index + 1}
            if metrics.step % args.save_every == 0:
                save_latest(next_cursor)
            if args.max_steps is not None and metrics.step >= args.max_steps:
                stop = next_cursor["trace_index"] < len(train_traces)
                if stop:
                    save_latest(next_cursor)
                break
        if stop:
            break

        cursor = {"epoch": epoch + 1, "trace_index": 0}
        validation = _evaluate(trainer, validation_traces)
        improved = validation["macro_field_accuracy"] > best_accuracy
        validation_record = {
            "epoch": epoch + 1,
            "global_step": trainer.step_count,
            **validation,
            "validation_sha256": validation_sha,
        }
        _write_validation_record(validation_log, validation_record)
        if improved:
            best_accuracy = float(validation["macro_field_accuracy"])
            best_digest = export_model_weights(
                model, best_weights, step=trainer.step_count,
                tokenizer_fingerprint=tokenizer.fingerprint,
            )
            status.update({
                "best_validation_accuracy": best_accuracy,
                "best_model_weights": "checkpoints/best_model_weights.pt",
                "best_model_weights_sha256": best_digest,
                "best_model_weights_step": trainer.step_count,
                "best_validation": validation_record,
            })
        save_latest(cursor)
        print(json.dumps({
            "status": "epoch_validated",
            **validation_record,
            "best_validation_accuracy": best_accuracy,
            "new_best": improved,
        }), flush=True)

    if trainer.step_count == 0:
        raise ValueError("no Stage-2 cognitive traces were trained")
    if not stop:
        cursor = {"epoch": args.epochs, "trace_index": 0}
    save_latest(cursor)
    status.update({
        "status": (
            "stage2_training_complete"
            if not stop and cursor["epoch"] >= args.epochs
            else "training_in_progress"
        ),
        "global_step": trainer.step_count,
        "data_cursor": cursor,
        "best_validation_accuracy": best_accuracy if best_accuracy >= 0 else None,
    })
    _write_json_atomic(status_path, status)
    print(json.dumps({
        "status": status["status"],
        "global_step": trainer.step_count,
        "checkpoint": str(latest_checkpoint),
        "stage2_workspace": str(stage2_dir),
        "model_package_unchanged": True,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
