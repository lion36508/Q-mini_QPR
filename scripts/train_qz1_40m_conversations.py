#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train the QZ1 40M conversational Brain+Memory model from approved JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import tempfile
import unicodedata

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from qz1.brain_memory_40m import QZ1BrainMemory40M
from qz1.conversation_data import collate_conversations, iter_conversation_jsonl
from qz1.conversation_tokenizer import ByteConversationTokenizer
from qz1.package_integrity import sha256_file, verify_package_integrity
from qz1.conversation_training import (
    ConversationTrainerConfig,
    QZ1ConversationTrainer,
    evaluate_conversations,
    load_initial_checkpoint,
)
from qz1.v4 import QMiniLDLV4Config


def resolve_approved_dataset(
    package: Path,
    relative_name: str,
    *,
    expected_split: str = "train",
) -> tuple[Path, str]:
    """Resolve one approved dataset without following paths outside the package.

    The data directory itself, the manifest, and every dataset path are
    containment-checked after symlink resolution. The manifest is the trust
    root for corpus provenance, so it cannot be supplied through a symlink.
    """
    package_root = package.expanduser().resolve()
    if not package_root.is_dir():
        raise FileNotFoundError(package_root)
    invalid_path_message = (
        "training dataset path must be a canonical relative path "
        "inside the package data directory"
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
        or relative_path.parts[0] == "data"
        or re.match(r"^[A-Za-z]:", relative_name) is not None
    ):
        raise ValueError(invalid_path_message)
    if expected_split not in ("train", "validation"):
        raise ValueError("expected_split must be 'train' or 'validation'")

    data_link = package_root / "data"
    if data_link.is_symlink():
        raise ValueError("package data directory must not be a symlink")
    data_root = data_link.resolve()
    try:
        data_root.relative_to(package_root)
    except ValueError as exc:
        raise ValueError("package data directory must remain inside the package root") from exc
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    source = (data_root / relative_path).resolve()
    try:
        source.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("training JSONL must be inside the package data directory") from exc
    if not source.is_file():
        raise FileNotFoundError(source)

    manifest_link = data_root / "dataset_manifest.json"
    if manifest_link.is_symlink():
        raise ValueError("dataset manifest must not be a symlink")
    manifest_path = manifest_link.resolve()
    try:
        manifest_path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("dataset manifest must remain inside the package data directory") from exc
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
        raise ValueError(
            "dataset manifest must contain exactly one entry for this file"
        )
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


def _canonical_conversation_hash(record: object, *, source: Path, line_number: int) -> str:
    """Hash normalized role/content pairs for exact and whitespace-normalized dedup."""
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
        normalized_content = unicodedata.normalize(
            "NFKC", message["content"]
        )
        normalized_content = re.sub(r"\s+", " ", normalized_content).strip()
        canonical.append({
            "role": message["role"],
            "content": normalized_content,
        })
    encoded = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def audit_conversation_splits(
    train_path: Path,
    validation_path: Path,
) -> dict[str, int]:
    """Reject duplicate conversations within either split and train/val leakage.

    Uses a temporary SQLite index instead of keeping millions of fingerprints
    in Python memory. Unicode compatibility normalization and whitespace
    collapsing catch common exact/format-only duplicates.
    """
    with tempfile.TemporaryDirectory(prefix="qz1-split-audit-") as temporary:
        database_path = Path(temporary) / "conversation-fingerprints.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            connection.execute(
                "CREATE TABLE train_fingerprints (digest TEXT PRIMARY KEY)"
            )
            connection.execute(
                "CREATE TABLE validation_fingerprints (digest TEXT PRIMARY KEY)"
            )

            train_count = 0
            with train_path.open("r", encoding="utf-8") as handle:
                for line_number, raw in enumerate(handle, start=1):
                    if not raw.strip():
                        continue
                    try:
                        record = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"{train_path}:{line_number}: invalid JSONL record"
                        ) from exc
                    digest = _canonical_conversation_hash(
                        record, source=train_path, line_number=line_number
                    )
                    try:
                        connection.execute(
                            "INSERT INTO train_fingerprints(digest) VALUES (?)",
                            (digest,),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(
                            f"{train_path}:{line_number}: duplicate training conversation"
                        ) from exc
                    train_count += 1
            connection.commit()

            validation_count = 0
            with validation_path.open("r", encoding="utf-8") as handle:
                for line_number, raw in enumerate(handle, start=1):
                    if not raw.strip():
                        continue
                    try:
                        record = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"{validation_path}:{line_number}: invalid JSONL record"
                        ) from exc
                    digest = _canonical_conversation_hash(
                        record, source=validation_path, line_number=line_number
                    )
                    overlap = connection.execute(
                        "SELECT 1 FROM train_fingerprints WHERE digest = ?",
                        (digest,),
                    ).fetchone()
                    if overlap is not None:
                        raise ValueError(
                            f"{validation_path}:{line_number}: conversation overlaps training split"
                        )
                    try:
                        connection.execute(
                            "INSERT INTO validation_fingerprints(digest) VALUES (?)",
                            (digest,),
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


def iter_batches(
    path: Path,
    tokenizer: ByteConversationTokenizer,
    batch_size: int,
    *,
    shuffle_seed: int | None = None,
    shuffle_buffer_size: int = 1024,
    max_conversation_tokens: int = 32_768,
):
    """Yield deterministic batches; train uses bounded-buffer shuffle."""
    if (
        isinstance(max_conversation_tokens, bool)
        or not isinstance(max_conversation_tokens, int)
        or max_conversation_tokens < 2
    ):
        raise ValueError("max_conversation_tokens must be an integer >= 2")
    rows = []
    if shuffle_seed is None:
        for example in iter_conversation_jsonl(
            path, tokenizer, max_conversation_tokens=max_conversation_tokens
        ):
            rows.append(example)
            if len(rows) == batch_size:
                yield collate_conversations(rows)
                rows = []
        if rows:
            yield collate_conversations(rows)
        return

    if shuffle_buffer_size <= 0:
        raise ValueError("shuffle_buffer_size must be positive")
    rng = random.Random(shuffle_seed)
    pending = []
    batch = []
    for example in iter_conversation_jsonl(
        path, tokenizer, max_conversation_tokens=max_conversation_tokens
    ):
        if len(pending) < shuffle_buffer_size:
            pending.append(example)
            continue
        index = rng.randrange(len(pending))
        selected = pending[index]
        pending[index] = example
        batch.append(selected)
        if len(batch) == batch_size:
            yield collate_conversations(batch)
            batch = []
    rng.shuffle(pending)
    for example in pending:
        batch.append(example)
        if len(batch) == batch_size:
            yield collate_conversations(batch)
            batch = []
    if batch:
        yield collate_conversations(batch)


def write_package_manifest(path: Path, payload: dict) -> None:
    """Atomically persist package lifecycle status and run provenance."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_validation_record(path: Path, record: dict) -> None:
    """Atomically upsert one epoch record; retries never duplicate an epoch."""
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
                        f"{path}:{line_number}: invalid validation JSONL record"
                    ) from exc
                epoch = previous.get("epoch") if isinstance(previous, dict) else None
                if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
                    raise ValueError(f"{path}:{line_number}: invalid validation epoch")
                records[epoch] = previous
    epoch = record.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise ValueError("validation record requires a positive epoch")
    records[epoch] = record

    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for key in sorted(records):
            handle.write(json.dumps(records[key], allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the QZ1 40M Brain+Memory conversational model."
    )
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--train-jsonl", required=True, help="path relative to PACKAGE/data")
    parser.add_argument("--validation-jsonl", required=True, help="held-out validation file relative to PACKAGE/data")
    parser.add_argument("--device", choices=("cpu", "cuda", "tpu"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--max-conversation-tokens", type=int, default=32_768)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-learning-rate-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--shuffle-buffer-size", type=int, default=1024)
    parser.add_argument("--overwrite-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if (
        args.batch_size <= 0 or args.epochs <= 0 or args.save_every <= 0
        or args.chunk_size <= 0 or args.shuffle_buffer_size <= 0
        or args.max_conversation_tokens < 2
    ):
        raise ValueError(
            "batch-size, epochs, save-every, chunk-size and shuffle-buffer-size "
            "must be positive; max-conversation-tokens must be at least 2"
        )
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("max-steps must be positive when supplied")
    if args.warmup_steps < 0:
        raise ValueError("warmup-steps must be non-negative")
    if (
        not math.isfinite(args.min_learning_rate_ratio)
        or not 0.0 <= args.min_learning_rate_ratio <= 1.0
    ):
        raise ValueError("min-learning-rate-ratio must be finite and in [0, 1]")

    package = args.package.expanduser().resolve()
    if not package.is_dir():
        raise FileNotFoundError(package)
    package_integrity = verify_package_integrity(package)
    if args.device == "tpu":
        try:
            import torch_tpu  # noqa: F401 - registers the native TorchTPU device
        except ImportError as exc:
            raise RuntimeError(
                "device=tpu requires the current torch_tpu package in a TPU runtime"
            ) from exc
        device = torch.device("tpu")
        probe = torch.randn(2, 2, device=device)
        if probe.device.type != "tpu":
            raise RuntimeError("TorchTPU device probe did not return a TPU tensor")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device=cuda requested but CUDA is unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # manifest.json and SHA256SUMS are immutable build-time provenance.
    # Mutable training progress and checkpoint digests live separately.
    package_manifest = json.loads(
        (package / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(package_manifest, dict)
        or package_manifest.get("package_name") != "QZ1-Brain-Memory-40M"
        or package_manifest.get("package_status") not in (
            "initialized_not_trained",
            "training_in_progress",
            "stage1_language_training_complete",
        )
        or package_manifest.get("components", {}).get("environment", {}).get("included") is not False
    ):
        raise ValueError("package manifest is not a valid environment-free QZ1 40M model")
    tokenizer = ByteConversationTokenizer.load(package / "tokenizer.json")
    dataset_path, train_fingerprint = resolve_approved_dataset(
        package, args.train_jsonl, expected_split="train"
    )
    validation_path, validation_fingerprint = resolve_approved_dataset(
        package, args.validation_jsonl, expected_split="validation"
    )
    if dataset_path == validation_path or train_fingerprint == validation_fingerprint:
        raise ValueError("training and validation data must be distinct files with distinct content")
    split_counts = audit_conversation_splits(dataset_path, validation_path)
    steps_per_epoch = (
        split_counts["train_conversations"] + args.batch_size - 1
    ) // args.batch_size
    total_training_steps = max(1, steps_per_epoch * args.epochs)
    effective_warmup_steps = min(
        args.warmup_steps,
        max(0, total_training_steps - 1),
    )
    dataset_fingerprint = hashlib.sha256(json.dumps({
        "train_sha256": train_fingerprint,
        "validation_sha256": validation_fingerprint,
        "shuffle_seed": args.seed,
        "shuffle_buffer_size": args.shuffle_buffer_size,
        "max_conversation_tokens": args.max_conversation_tokens,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    config_payload = json.loads(
        (package / "model_config.json").read_text(encoding="utf-8")
    )
    actual_parameters = config_payload.get("actual_parameters")
    if (
        isinstance(actual_parameters, bool)
        or not isinstance(actual_parameters, int)
        or not 39_900_000 <= actual_parameters <= 40_100_000
    ):
        raise ValueError("package parameter count is outside the approved 40M budget")
    model_config = QMiniLDLV4Config(**config_payload["model_config"])
    model = QZ1BrainMemory40M(model_config)
    load_initial_checkpoint(
        model,
        package / "initial_checkpoint.pt",
        tokenizer_fingerprint=tokenizer.fingerprint,
    )
    trainer = QZ1ConversationTrainer(
        model,
        tokenizer_fingerprint=tokenizer.fingerprint,
        dataset_fingerprint=dataset_fingerprint,
        config=ConversationTrainerConfig(
            chunk_size=args.chunk_size,
            learning_rate=args.learning_rate,
            warmup_steps=effective_warmup_steps,
            total_steps=total_training_steps,
            min_learning_rate_ratio=args.min_learning_rate_ratio,
        ),
        device=device,
    )

    training_status_path = package / "training_status.json"
    if training_status_path.is_file() and not args.overwrite_checkpoint:
        training_status = json.loads(
            training_status_path.read_text(encoding="utf-8")
        )
        if (
            not isinstance(training_status, dict)
            or training_status.get("format") != "qz1-training-status-v1"
        ):
            raise ValueError("unsupported training_status.json")
    else:
        training_status = {
            "format": "qz1-training-status-v1",
            "status": "not_started",
        }

    checkpoint_dir = package / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "latest_checkpoint.pt"
    best_checkpoint_path = checkpoint_dir / "best_validation_checkpoint.pt"
    best_loss_path = checkpoint_dir / "best_validation.json"
    reports_dir = package / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    validation_log_path = reports_dir / "validation.jsonl"
    cursor = {"epoch": 0, "batch_index": 0}
    best_validation_loss = float("inf")
    best_payload = None
    if args.overwrite_checkpoint:
        for stale in (
            checkpoint_path,
            best_checkpoint_path,
            best_loss_path,
            validation_log_path,
            training_status_path,
        ):
            if stale.is_file():
                stale.unlink()
    elif checkpoint_path.is_file():
        restored = trainer.load_checkpoint(checkpoint_path)
        if restored is not None:
            cursor = restored
        if best_loss_path.is_file() and best_checkpoint_path.is_file():
            best_payload = json.loads(best_loss_path.read_text(encoding="utf-8"))
            if not isinstance(best_payload, dict):
                raise ValueError("best validation metadata must be a JSON object")
            best_validation_loss = float(best_payload["loss"])
            recorded_digest = best_payload.get("checkpoint_sha256")
            if (
                not math.isfinite(best_validation_loss)
                or not isinstance(recorded_digest, str)
                or sha256_file(best_checkpoint_path) != recorded_digest
            ):
                raise ValueError("best-validation checkpoint integrity check failed")
        elif best_loss_path.exists() or best_checkpoint_path.exists():
            # A crash between the best-checkpoint and best-metadata atomic
            # writes leaves an orphan. Discard the orphan and recompute it
            # from the next fully validated epoch.
            best_loss_path.unlink(missing_ok=True)
            best_checkpoint_path.unlink(missing_ok=True)

    if args.max_steps is None or trainer.step_count < args.max_steps:
        training_status.update({
            "format": "qz1-training-status-v1",
            "status": "training_in_progress",
            "train_sha256": train_fingerprint,
            "validation_sha256": validation_fingerprint,
            "dataset_fingerprint": dataset_fingerprint,
            "split_counts": split_counts,
            "shuffle_seed": args.seed,
            "shuffle_buffer_size": args.shuffle_buffer_size,
            "max_conversation_tokens": args.max_conversation_tokens,
            "learning_rate": args.learning_rate,
            "warmup_steps": effective_warmup_steps,
            "total_steps": total_training_steps,
            "min_learning_rate_ratio": args.min_learning_rate_ratio,
            "started_step": trainer.step_count,
            "global_step": trainer.step_count,
            "data_cursor": cursor,
            "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
        })
        write_package_manifest(training_status_path, training_status)

    print(json.dumps({
        "status": "training_started",
        "device": str(device),
        "parameter_count": model.parameter_count(trainable_only=False),
        "package_integrity": package_integrity,
        "dataset": str(dataset_path),
        "train_sha256": train_fingerprint,
        "validation_sha256": validation_fingerprint,
        "split_counts": split_counts,
        "dataset_fingerprint": dataset_fingerprint,
        "shuffle_seed": args.seed,
        "shuffle_buffer_size": args.shuffle_buffer_size,
        "max_conversation_tokens": args.max_conversation_tokens,
        "resume_step": trainer.step_count,
        "resume_cursor": cursor,
        "chunk_size": args.chunk_size,
        "learning_rate": args.learning_rate,
        "warmup_steps": effective_warmup_steps,
        "total_steps": total_training_steps,
        "min_learning_rate_ratio": args.min_learning_rate_ratio,
    }, indent=2))

    starting_step = trainer.step_count
    if args.max_steps is not None and trainer.step_count >= args.max_steps:
        digest = trainer.save_checkpoint(checkpoint_path, data_cursor=cursor)
        training_status.update({
            "global_step": trainer.step_count,
            "data_cursor": cursor,
            "latest_checkpoint_sha256": digest,
        })
        write_package_manifest(training_status_path, training_status)
        print(json.dumps({
            "status": "already_at_max_steps",
            "global_step": trainer.step_count,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": digest,
            "data_cursor": cursor,
        }, indent=2))
        return 0
    stop = False
    for epoch in range(cursor["epoch"], args.epochs):
        skipped = cursor["batch_index"] if epoch == cursor["epoch"] else 0
        batch_iterator = iter(iter_batches(
            dataset_path,
            tokenizer,
            args.batch_size,
            shuffle_seed=args.seed + epoch,
            shuffle_buffer_size=args.shuffle_buffer_size,
            max_conversation_tokens=args.max_conversation_tokens,
        ))
        for batch_index, raw_batch in enumerate(batch_iterator):
            if batch_index < skipped:
                continue
            batch = {key: value.to(device) for key, value in raw_batch.items()}
            metrics = trainer.train_batch(batch)
            next_cursor = {"epoch": epoch, "batch_index": batch_index + 1}
            if metrics.step % args.save_every == 0:
                digest = trainer.save_checkpoint(
                    checkpoint_path, data_cursor=next_cursor
                )
                training_status.update({
                    "status": "training_in_progress",
                    "global_step": trainer.step_count,
                    "data_cursor": next_cursor,
                    "latest_checkpoint_sha256": digest,
                })
                write_package_manifest(training_status_path, training_status)
                print(json.dumps({
                    "step": metrics.step,
                    "loss": metrics.loss,
                    "gradient_norm": metrics.gradient_norm,
                    "learning_rate": metrics.learning_rate,
                    "supervised_tokens": metrics.supervised_tokens,
                    "chunks": metrics.chunks,
                    "checkpoint_sha256": digest,
                }), flush=True)
            if args.max_steps is not None and metrics.step >= args.max_steps:
                # If this was the final batch of the epoch, still run held-out
                # validation and mark the epoch complete. Otherwise leave the
                # next untrained batch as the exact resume cursor.
                try:
                    next(batch_iterator)
                except StopIteration:
                    stop = False
                else:
                    digest = trainer.save_checkpoint(
                        checkpoint_path, data_cursor=next_cursor
                    )
                    training_status.update({
                        "status": "training_in_progress",
                        "global_step": trainer.step_count,
                        "data_cursor": next_cursor,
                        "latest_checkpoint_sha256": digest,
                    })
                    write_package_manifest(training_status_path, training_status)
                    stop = True
                break
        if stop:
            break
        # Do not advance the durable data cursor until validation has
        # completed. If validation is interrupted, resume from the latest
        # mid-epoch checkpoint and replay the tail of this epoch safely.
        cursor = {"epoch": epoch + 1, "batch_index": 0}

        validation_metrics = evaluate_conversations(
            model,
            iter_batches(
                validation_path,
                tokenizer,
                args.batch_size,
                max_conversation_tokens=args.max_conversation_tokens,
            ),
            chunk_size=args.chunk_size,
            device=device,
        )
        validation_record = {
            "epoch": epoch + 1,
            "global_step": trainer.step_count,
            "loss": validation_metrics.loss,
            "perplexity": (
                validation_metrics.perplexity
                if math.isfinite(validation_metrics.perplexity) else None
            ),
            "supervised_tokens": validation_metrics.supervised_tokens,
            "batches": validation_metrics.batches,
            "validation_sha256": validation_fingerprint,
        }

        improved = validation_metrics.loss < best_validation_loss
        if improved:
            best_validation_loss = validation_metrics.loss
            best_digest = trainer.save_checkpoint(
                best_checkpoint_path, data_cursor=cursor
            )
            best_payload = {
                "epoch": epoch + 1,
                "global_step": trainer.step_count,
                "loss": best_validation_loss,
                "perplexity": (
                    validation_metrics.perplexity
                    if math.isfinite(validation_metrics.perplexity) else None
                ),
                "checkpoint_sha256": best_digest,
                "validation_sha256": validation_fingerprint,
            }
            best_tmp = best_loss_path.with_suffix(".tmp")
            with best_tmp.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps(best_payload, indent=2, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(best_tmp, best_loss_path)

        # Persist the validation report first, then advance the latest
        # training checkpoint. A crash between these atomic writes replays
        # validation and upserts the same epoch rather than skipping it.
        write_validation_record(validation_log_path, validation_record)
        latest_digest = trainer.save_checkpoint(
            checkpoint_path, data_cursor=cursor
        )
        training_status.update({
            "status": "training_in_progress",
            "global_step": trainer.step_count,
            "data_cursor": cursor,
            "latest_checkpoint_sha256": latest_digest,
            "last_validation": validation_record,
            "best_validation_loss": best_validation_loss,
            "best_checkpoint_sha256": (
                best_payload["checkpoint_sha256"] if best_payload is not None
                else None
            ),
        })
        write_package_manifest(training_status_path, training_status)
        print(json.dumps({
            "status": "epoch_validated",
            **validation_record,
            "checkpoint_sha256": latest_digest,
            "best_validation_loss": best_validation_loss,
            "new_best": improved,
        }), flush=True)

    if trainer.step_count == starting_step and starting_step == 0:
        raise ValueError("the approved dataset produced no trainable conversation batches")
    final_cursor = cursor if not stop else next_cursor
    digest = trainer.save_checkpoint(checkpoint_path, data_cursor=final_cursor)
    training_status.update({
        "format": "qz1-training-status-v1",
        "status": (
            "stage1_language_training_complete"
            if not stop and final_cursor["epoch"] >= args.epochs
            else "training_in_progress"
        ),
        "global_step": trainer.step_count,
        "data_cursor": final_cursor,
        "train_sha256": train_fingerprint,
        "validation_sha256": validation_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "best_validation_loss": (
            best_validation_loss if math.isfinite(best_validation_loss) else None
        ),
        "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
        "latest_checkpoint_sha256": digest,
        "best_checkpoint": (
            "checkpoints/best_validation_checkpoint.pt"
            if best_checkpoint_path.is_file() else None
        ),
        "best_checkpoint_sha256": (
            best_payload["checkpoint_sha256"] if best_payload is not None
            else None
        ),
    })
    write_package_manifest(training_status_path, training_status)
    print(json.dumps({
        "status": "training_stopped",
        "global_step": trainer.step_count,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": digest,
        "data_cursor": final_cursor,
        "dataset_sha256": dataset_fingerprint,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
