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

from qz1.brain_memory_40m import QZ1BrainMemory40M, build_qz1_40m_model
from qz1_training.conversation_data import collate_conversations, iter_conversation_jsonl
from qz1.conversation_tokenizer import ByteConversationTokenizer
from qz1.package_integrity import sha256_file, verify_package_integrity
from qz1_training.conversation_training import (
    ConversationTrainerConfig,
    QZ1ConversationTrainer,
    evaluate_conversations,
    load_initial_checkpoint,
)
from qz1.v4 import QMiniLDLV4Config
from qz1_training.checkpoints import export_model_weights
from qz1_training.workspace import (
    ensure_workspace_directory,
    verify_workspace_binding,
    workspace_file_path,
)


def resolve_approved_dataset(
    training_dir: Path,
    relative_name: str,
    *,
    expected_split: str = "train",
) -> tuple[Path, str]:
    """Resolve an approved dataset under the real training workspace data root.

    All user-supplied paths are relative to WORKSPACE/data. Symlinks are
    checked after resolution so nested links cannot escape the data root.
    The workspace data directory and manifest themselves may not be symlinks.
    """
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
        raise ValueError(
            "training workspace data directory must remain inside the workspace"
        ) from exc
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    source = (data_root / relative_path).resolve()
    try:
        source.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(
            "training JSONL must be inside the training workspace data directory"
        ) from exc
    if not source.is_file():
        raise FileNotFoundError(source)

    manifest_link = data_root / "dataset_manifest.json"
    if manifest_link.is_symlink():
        raise ValueError("dataset manifest must not be a symlink")
    manifest_path = manifest_link.resolve()
    try:
        manifest_path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(
            "dataset manifest must remain inside the training workspace data directory"
        ) from exc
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



def resolve_approved_conversation_splits(
    training_dir: Path,
) -> tuple[Path, Path, str, str, dict[str, int]]:
    """Resolve exactly one approved JSONL file for each conversation split.

    The filenames are intentionally dataset-neutral so curated casual-chat
    corpora can be used alongside the existing OASST1 importer. Provenance,
    license, pinned revision, workspace containment and file hashes are still
    checked by the same strict resolver used by the original OASST1 path.
    """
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
            requirement = (
                "pinned dataset revision"
                if field == "version"
                else field
            )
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
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if shuffle_seed is not None and (
        isinstance(shuffle_seed, bool) or not isinstance(shuffle_seed, int)
    ):
        raise TypeError("shuffle_seed must be an integer or None")
    if (
        isinstance(shuffle_buffer_size, bool)
        or not isinstance(shuffle_buffer_size, int)
        or shuffle_buffer_size <= 0
    ):
        raise ValueError("shuffle_buffer_size must be a positive integer")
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


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically replace a regular workspace file without predictable temp paths."""
    if path.is_symlink():
        raise ValueError(f"workspace output cannot be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_training_status(path: Path, payload: dict) -> None:
    """Atomically persist training progress outside the immutable model package."""
    _atomic_write_text(
        path,
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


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

    content = "".join(
        json.dumps(records[key], allow_nan=False) + "\n"
        for key in sorted(records)
    )
    _atomic_write_text(path, content)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the QZ1 40M model using a separate CPU-only PyTorch workspace."
    )
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--train-jsonl", required=True, help="path relative to TRAINING_DIR/data")
    parser.add_argument("--validation-jsonl", required=True, help="held-out path relative to TRAINING_DIR/data")
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--max-conversation-tokens", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--min-learning-rate-ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--shuffle-buffer-size", type=int, default=None)
    parser.add_argument("--overwrite-checkpoint", action="store_true")
    return parser.parse_args()


def _load_workspace_config(training_dir: Path) -> dict[str, object]:
    config_path = workspace_file_path(training_dir, "training_config.json")
    if not config_path.is_file():
        raise FileNotFoundError(
            f"{config_path} is missing; initialize the separate training workspace first"
        )
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "qz1-training-config-v1"
        or payload.get("framework") != "PyTorch"
        or payload.get("device") != "cpu"
        or payload.get("precision") != "float32"
    ):
        raise ValueError("training_config.json must specify CPU-only PyTorch FP32 training")
    required = (
        "cpu_threads", "batch_size", "epochs", "save_every", "chunk_size",
        "max_conversation_tokens", "learning_rate", "warmup_steps",
        "min_learning_rate_ratio", "seed", "shuffle_buffer_size",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError("training_config.json is missing: " + ", ".join(missing))
    integer_fields = (
        "cpu_threads", "batch_size", "epochs", "save_every", "chunk_size",
        "max_conversation_tokens", "warmup_steps", "seed", "shuffle_buffer_size",
    )
    for name in integer_fields:
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"training_config.json field {name} must be an integer")
    if (
        payload["cpu_threads"] <= 0
        or payload["batch_size"] <= 0
        or payload["epochs"] <= 0
        or payload["save_every"] <= 0
        or payload["chunk_size"] <= 0
        or payload["max_conversation_tokens"] < 2
        or payload["warmup_steps"] < 0
        or payload["shuffle_buffer_size"] <= 0
    ):
        raise ValueError("training_config.json contains a non-positive or out-of-range integer")
    for name in ("learning_rate", "min_learning_rate_ratio"):
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"training_config.json field {name} must be finite numeric")
    if payload["learning_rate"] <= 0 or not 0.0 <= payload["min_learning_rate_ratio"] <= 1.0:
        raise ValueError("training_config.json learning-rate values are out of range")
    return payload


def main() -> int:
    args = _parse_args()
    model_package = args.model_package.expanduser().resolve()
    training_dir = args.training_dir.expanduser().resolve()
    if not model_package.is_dir():
        raise FileNotFoundError(model_package)
    if not training_dir.is_dir():
        raise FileNotFoundError(
            f"{training_dir} does not exist; initialize it with "
            "scripts/init_qz1_40m_training_workspace.py"
        )
    if (
        model_package == training_dir
        or model_package in training_dir.parents
        or training_dir in model_package.parents
    ):
        raise ValueError("model package and training workspace must be separate, non-nested directories")

    workspace_config = _load_workspace_config(training_dir)
    workspace_binding = verify_workspace_binding(training_dir, model_package)
    for name in (
        "cpu_threads", "batch_size", "epochs", "save_every", "chunk_size",
        "max_conversation_tokens", "learning_rate", "warmup_steps",
        "min_learning_rate_ratio", "seed", "shuffle_buffer_size",
    ):
        if getattr(args, name) is None:
            setattr(args, name, workspace_config[name])

    if (
        args.batch_size <= 0 or args.epochs <= 0 or args.save_every <= 0
        or args.chunk_size <= 0 or args.shuffle_buffer_size <= 0
        or args.max_conversation_tokens < 2 or args.cpu_threads <= 0
    ):
        raise ValueError(
            "CPU threads, batch size, epochs, save interval, chunk size and "
            "shuffle buffer must be positive; max conversation tokens must be at least 2"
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
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning-rate must be finite and positive")

    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cpu")
    package_integrity = verify_package_integrity(model_package)

    # The model package is immutable. All mutable training files live under
    # training_dir and are never written back into model_package.
    package_manifest = json.loads(
        (model_package / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(package_manifest, dict)
        or package_manifest.get("package_name") != "QZ1-Brain-Memory-40M"
        or package_manifest.get("package_status") != "initialized_not_trained"
        or package_manifest.get("components", {}).get("environment", {}).get("included") is not False
        or package_manifest.get("training_system", {}).get("included") is not False
    ):
        raise ValueError("package manifest is not a valid environment-free QZ1 40M model")
    tokenizer = ByteConversationTokenizer.load(model_package / "tokenizer.json")
    dataset_path, train_fingerprint = resolve_approved_dataset(
        training_dir, args.train_jsonl, expected_split="train"
    )
    validation_path, validation_fingerprint = resolve_approved_dataset(
        training_dir, args.validation_jsonl, expected_split="validation"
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
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "cpu_threads": args.cpu_threads,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    config_payload = json.loads(
        (model_package / "model_config.json").read_text(encoding="utf-8")
    )
    actual_parameters = config_payload.get("actual_parameters")
    if (
        isinstance(actual_parameters, bool)
        or not isinstance(actual_parameters, int)
        or not 39_900_000 <= actual_parameters <= 40_100_000
    ):
        raise ValueError("package parameter count is outside the approved 40M budget")
    model_config = QMiniLDLV4Config(**config_payload["model_config"])
    model = build_qz1_40m_model(config=model_config)
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise RuntimeError("Stage-1 model construction must remain CPU-only")
    load_initial_checkpoint(
        model,
        model_package / "initial_checkpoint.pt",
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

    training_status_path = workspace_file_path(
        training_dir, "training_status.json"
    )
    model_manifest_digest = workspace_binding["model_package_manifest_sha256"]
    if training_status_path.is_file() and not args.overwrite_checkpoint:
        training_status = json.loads(
            training_status_path.read_text(encoding="utf-8")
        )
        if (
            not isinstance(training_status, dict)
            or training_status.get("format") != "qz1-training-status-v1"
        ):
            raise ValueError("unsupported training_status.json")
        if training_status.get("model_package_manifest_sha256") != model_manifest_digest:
            raise ValueError("training workspace is bound to a different model package")
        if training_status.get("tokenizer_fingerprint") != tokenizer.fingerprint:
            raise ValueError("training workspace tokenizer fingerprint mismatch")
    else:
        training_status = {
            "format": "qz1-training-status-v1",
            "status": "not_started",
            "model_package_manifest_sha256": model_manifest_digest,
            "model_package_revision": package_manifest.get("source_revision"),
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "device": "cpu",
            "precision": "float32",
            "cpu_threads": args.cpu_threads,
        }

    checkpoint_dir = ensure_workspace_directory(training_dir, "checkpoints")
    checkpoint_path = workspace_file_path(
        training_dir, "checkpoints/latest_checkpoint.pt"
    )
    best_checkpoint_path = workspace_file_path(
        training_dir, "checkpoints/best_validation_checkpoint.pt"
    )
    latest_model_weights_path = workspace_file_path(
        training_dir, "checkpoints/latest_model_weights.pt"
    )
    best_model_weights_path = workspace_file_path(
        training_dir, "checkpoints/best_model_weights.pt"
    )
    best_loss_path = workspace_file_path(
        training_dir, "checkpoints/best_validation.json"
    )
    reports_dir = ensure_workspace_directory(training_dir, "reports")
    validation_log_path = workspace_file_path(
        training_dir, "reports/validation.jsonl"
    )
    cursor = {"epoch": 0, "batch_index": 0}
    best_validation_loss = float("inf")
    best_payload = None
    if (
        not args.overwrite_checkpoint
        and not checkpoint_path.is_file()
        and isinstance(training_status.get("global_step"), int)
        and not isinstance(training_status.get("global_step"), bool)
        and training_status.get("global_step", 0) > 0
    ):
        raise ValueError(
            "training status reports progress but latest checkpoint is missing"
        )
    if args.overwrite_checkpoint:
        for stale in (
            checkpoint_path,
            best_checkpoint_path,
            latest_model_weights_path,
            best_model_weights_path,
            best_loss_path,
            validation_log_path,
            training_status_path,
        ):
            if stale.is_file():
                stale.unlink()
    elif checkpoint_path.is_file():
        expected_checkpoint_digest = training_status.get("latest_checkpoint_sha256")
        if (
            training_status.get("latest_checkpoint") != "checkpoints/latest_checkpoint.pt"
            or not isinstance(expected_checkpoint_digest, str)
            or len(expected_checkpoint_digest) != 64
            or any(character not in "0123456789abcdef" for character in expected_checkpoint_digest)
            or sha256_file(checkpoint_path) != expected_checkpoint_digest
        ):
            raise ValueError(
                "latest training checkpoint is not authenticated by training_status.json"
            )
        if training_status.get("dataset_fingerprint") != dataset_fingerprint:
            raise ValueError("training status dataset fingerprint mismatch")
        if training_status.get("tokenizer_fingerprint") != tokenizer.fingerprint:
            raise ValueError("training status tokenizer fingerprint mismatch")
        if training_status.get("device") != "cpu" or training_status.get("precision") != "float32":
            raise ValueError("refusing to resume a non-CPU-FP32 training workspace")
        restored = trainer.load_checkpoint(checkpoint_path)
        if restored is not None:
            cursor = restored
        if best_loss_path.is_file() and best_checkpoint_path.is_file():
            best_payload = json.loads(best_loss_path.read_text(encoding="utf-8"))
            if not isinstance(best_payload, dict):
                raise ValueError("best validation metadata must be a JSON object")
            best_validation_loss = float(best_payload["loss"])
            recorded_digest = best_payload.get("checkpoint_sha256")
            recorded_weights_digest = best_payload.get("model_weights_sha256")
            if (
                not math.isfinite(best_validation_loss)
                or not isinstance(recorded_digest, str)
                or sha256_file(best_checkpoint_path) != recorded_digest
                or not isinstance(recorded_weights_digest, str)
                or not best_model_weights_path.is_file()
                or sha256_file(best_model_weights_path) != recorded_weights_digest
            ):
                raise ValueError("best-validation checkpoint or inference weights failed integrity checks")
        elif best_loss_path.exists() or best_checkpoint_path.exists() or best_model_weights_path.exists():
            # A crash between the best-checkpoint and best-metadata atomic
            # writes leaves an orphan. Discard the orphan and recompute it
            # from the next fully validated epoch.
            best_loss_path.unlink(missing_ok=True)
            best_checkpoint_path.unlink(missing_ok=True)
            best_model_weights_path.unlink(missing_ok=True)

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
            "cpu_threads": args.cpu_threads,
            "precision": "float32",
            "device": "cpu",
            "model_package_manifest_sha256": model_manifest_digest,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "started_step": trainer.step_count,
            "global_step": trainer.step_count,
            "data_cursor": cursor,
            "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
        })
        write_training_status(training_status_path, training_status)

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
        model_digest = export_model_weights(
            model, latest_model_weights_path, step=trainer.step_count,
            tokenizer_fingerprint=tokenizer.fingerprint,
        )
        training_status.update({
            "global_step": trainer.step_count,
            "data_cursor": cursor,
            "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
            "latest_checkpoint_sha256": digest,
            "latest_model_weights": "checkpoints/latest_model_weights.pt",
            "latest_model_weights_sha256": model_digest,
            "latest_model_weights_step": trainer.step_count,
        })
        write_training_status(training_status_path, training_status)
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
                model_digest = export_model_weights(
                    model, latest_model_weights_path, step=trainer.step_count,
                    tokenizer_fingerprint=tokenizer.fingerprint,
                )
                training_status.update({
                    "status": "training_in_progress",
                    "global_step": trainer.step_count,
                    "data_cursor": next_cursor,
                    "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
                    "latest_checkpoint_sha256": digest,
                    "latest_model_weights": "checkpoints/latest_model_weights.pt",
                    "latest_model_weights_sha256": model_digest,
                    "latest_model_weights_step": trainer.step_count,
                })
                write_training_status(training_status_path, training_status)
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
                    model_digest = export_model_weights(
                        model, latest_model_weights_path, step=trainer.step_count,
                        tokenizer_fingerprint=tokenizer.fingerprint,
                    )
                    training_status.update({
                        "status": "training_in_progress",
                        "global_step": trainer.step_count,
                        "data_cursor": next_cursor,
                        "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
                        "latest_checkpoint_sha256": digest,
                        "latest_model_weights": "checkpoints/latest_model_weights.pt",
                        "latest_model_weights_sha256": model_digest,
                        "latest_model_weights_step": trainer.step_count,
                    })
                    write_training_status(training_status_path, training_status)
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
            best_model_digest = export_model_weights(
                model, best_model_weights_path, step=trainer.step_count,
                tokenizer_fingerprint=tokenizer.fingerprint,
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
                "model_weights_sha256": best_model_digest,
                "validation_sha256": validation_fingerprint,
            }
            _atomic_write_text(
                best_loss_path,
                json.dumps(best_payload, indent=2, allow_nan=False) + "\n",
            )

        # Persist the validation report first, then advance the latest
        # training checkpoint. A crash between these atomic writes replays
        # validation and upserts the same epoch rather than skipping it.
        write_validation_record(validation_log_path, validation_record)
        latest_digest = trainer.save_checkpoint(
            checkpoint_path, data_cursor=cursor
        )
        latest_model_digest = export_model_weights(
            model, latest_model_weights_path, step=trainer.step_count,
            tokenizer_fingerprint=tokenizer.fingerprint,
        )
        training_status.update({
            "status": "training_in_progress",
            "global_step": trainer.step_count,
            "data_cursor": cursor,
            "latest_checkpoint": "checkpoints/latest_checkpoint.pt",
            "latest_checkpoint_sha256": latest_digest,
            "latest_model_weights": "checkpoints/latest_model_weights.pt",
            "latest_model_weights_sha256": latest_model_digest,
            "latest_model_weights_step": trainer.step_count,
            "last_validation": validation_record,
            "best_validation_loss": best_validation_loss,
            "best_checkpoint_sha256": (
                best_payload["checkpoint_sha256"] if best_payload is not None
                else None
            ),
            "best_model_weights": (
                "checkpoints/best_model_weights.pt" if best_payload is not None else None
            ),
            "best_model_weights_sha256": (
                best_payload["model_weights_sha256"] if best_payload is not None else None
            ),
            "best_model_weights_step": (
                best_payload["global_step"] if best_payload is not None else None
            ),
        })
        write_training_status(training_status_path, training_status)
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
    latest_model_digest = export_model_weights(
        model, latest_model_weights_path, step=trainer.step_count,
        tokenizer_fingerprint=tokenizer.fingerprint,
    )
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
        "latest_model_weights": "checkpoints/latest_model_weights.pt",
        "latest_model_weights_sha256": latest_model_digest,
        "latest_model_weights_step": trainer.step_count,
        "best_checkpoint": (
            "checkpoints/best_validation_checkpoint.pt"
            if best_checkpoint_path.is_file() else None
        ),
        "best_checkpoint_sha256": (
            best_payload["checkpoint_sha256"] if best_payload is not None
            else None
        ),
        "best_model_weights": (
            "checkpoints/best_model_weights.pt" if best_payload is not None else None
        ),
        "best_model_weights_sha256": (
            best_payload["model_weights_sha256"] if best_payload is not None else None
        ),
        "best_model_weights_step": (
            best_payload["global_step"] if best_payload is not None else None
        ),
    })
    write_training_status(training_status_path, training_status)
    print(json.dumps({
        "status": "training_stopped",
        "global_step": trainer.step_count,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": digest,
        "data_cursor": final_cursor,
        "dataset_sha256": dataset_fingerprint,
        "model_package_unchanged": (
            verify_package_integrity(model_package)["status"] == "verified"
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
