#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run explicit CPU wake-replay / anchored sleep consolidation for QZ1 40M."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from qz1.generation_40m import load_qz1_model_from_package
from qz1.package_integrity import verify_package_integrity
from qz1_training.checkpoints import export_model_weights, sha256_file
from qz1_training.conversation_data import collate_conversations, iter_conversation_jsonl
from qz1_training.inference import load_trained_qz1_model
from qz1_training.sleep_consolidation import QZ1SleepConsolidator
from qz1_training.workspace import verify_workspace_binding
from qz1.conversation_tokenizer import ByteConversationTokenizer


def resolve_sleep_dataset(
    training_dir: Path,
    relative_name: str,
    *,
    expected_split: str,
) -> tuple[Path, str]:
    """Resolve a manifest-approved replay or anchor JSONL within workspace/data."""
    data_root = (training_dir / "data").resolve()
    requested = data_root / relative_name
    current = requested
    while current != data_root and data_root in current.parents:
        if current.is_symlink():
            raise ValueError("sleep dataset paths cannot contain symlinks")
        current = current.parent
    source = requested.resolve()
    try:
        source.relative_to(data_root)
    except ValueError as exc:
        raise ValueError("sleep dataset path must remain inside training workspace data/") from exc
    if not source.is_file():
        raise FileNotFoundError(source)
    manifest = json.loads((data_root / "dataset_manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "qz1-dataset-manifest-v1"
        or manifest.get("status") != "approved"
        or not isinstance(manifest.get("datasets"), list)
    ):
        raise ValueError("sleep datasets require an approved dataset manifest")
    matches = [
        entry for entry in manifest["datasets"]
        if isinstance(entry, dict) and entry.get("file") == relative_name
    ]
    if len(matches) != 1:
        raise ValueError("manifest must contain exactly one entry for each sleep dataset")
    entry = matches[0]
    for key in ("source", "license", "version", "split", "sha256"):
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            raise ValueError(f"sleep dataset manifest requires non-empty {key}")
    if entry["split"] != expected_split:
        raise ValueError(f"{relative_name!r} must be split={expected_split!r}")
    digest = sha256_file(source)
    if entry["sha256"].lower() != digest:
        raise ValueError(f"sleep dataset SHA-256 mismatch for {relative_name}")
    return source, digest


def _read_batches(path: Path, tokenizer, *, max_tokens: int):
    batches = [
        collate_conversations([example])
        for example in iter_conversation_jsonl(
            path, tokenizer, max_conversation_tokens=max_tokens
        )
    ]
    if not batches:
        raise ValueError(f"{path} contains no complete conversations")
    return batches


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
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


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Consolidate QZ1 fast-memory replay into slow weights with an immutable anchor gate."
    )
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--replay-jsonl", required=True)
    parser.add_argument("--anchor-jsonl", required=True)
    parser.add_argument("--max-conversation-tokens", type=int, default=32768)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--max-anchor-increase", type=float, default=0.0)
    parser.add_argument("--rollback-attempts", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if isinstance(args.max_conversation_tokens, bool) or not isinstance(args.max_conversation_tokens, int) or args.max_conversation_tokens < 2:
        raise ValueError("max-conversation-tokens must be an integer >= 2")
    if isinstance(args.rollback_attempts, bool) or not isinstance(args.rollback_attempts, int) or args.rollback_attempts < 1:
        raise ValueError("rollback-attempts must be a positive integer")
    for name, value in (
        ("learning_rate", args.learning_rate),
        ("max_anchor_increase", args.max_anchor_increase),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite numeric")
    if args.learning_rate <= 0 or args.max_anchor_increase < 0:
        raise ValueError("learning-rate must be positive and anchor increase non-negative")

    model_package = args.model_package.expanduser().resolve()
    training_dir = args.training_dir.expanduser().resolve()
    binding = verify_workspace_binding(training_dir, model_package)
    if args.cpu_threads is None:
        config = json.loads((training_dir / "training_config.json").read_text(encoding="utf-8"))
        args.cpu_threads = config.get("cpu_threads", 1)
    if isinstance(args.cpu_threads, bool) or not isinstance(args.cpu_threads, int) or args.cpu_threads <= 0:
        raise ValueError("cpu-threads must be a positive integer")
    torch.set_num_threads(args.cpu_threads)

    model, tokenizer, base_metadata = load_trained_qz1_model(
        model_package, training_dir, prefer_best=True
    )
    if not base_metadata.get("trained") or not base_metadata.get("validated"):
        raise ValueError("Stage 4 requires a trained, held-out-validated Stage-1 base model")

    replay_path, replay_sha = resolve_sleep_dataset(
        training_dir, args.replay_jsonl, expected_split="sleep_replay"
    )
    anchor_path, anchor_sha = resolve_sleep_dataset(
        training_dir, args.anchor_jsonl, expected_split="sleep_anchor"
    )
    if replay_path == anchor_path or replay_sha == anchor_sha:
        raise ValueError("wake replay and immutable anchors must be distinct files")
    replay_batches = _read_batches(
        replay_path, tokenizer, max_tokens=args.max_conversation_tokens
    )
    anchor_batches = _read_batches(
        anchor_path, tokenizer, max_tokens=args.max_conversation_tokens
    )
    dataset_fingerprint = hashlib.sha256(json.dumps({
        "replay_sha256": replay_sha,
        "anchor_sha256": anchor_sha,
        "max_conversation_tokens": args.max_conversation_tokens,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    stage4_dir = training_dir / "stage4"
    if stage4_dir.is_symlink():
        raise ValueError("Stage-4 output directory cannot be a symlink")
    if stage4_dir.exists() and not stage4_dir.is_dir():
        raise NotADirectoryError(stage4_dir)
    stage4_dir.mkdir(parents=True, exist_ok=True)
    state_path = stage4_dir / "sleep_state.pt"
    status_path = stage4_dir / "sleep_status.json"
    weights_path = stage4_dir / "consolidated_model_weights.pt"
    if any(path.is_symlink() for path in (state_path, status_path, weights_path)):
        raise ValueError("Stage-4 state, status and weight files cannot be symlinks")
    status = {
        "format": "qz1-stage4-sleep-status-v1",
        "status": "not_started",
        "model_package_manifest_sha256": binding["model_package_manifest_sha256"],
        "stage1_base_weights_sha256": base_metadata["checkpoint_sha256"],
        "stage1_base_step": int(base_metadata["step"]),
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "replay_sha256": replay_sha,
        "anchor_sha256": anchor_sha,
        "device": "cpu",
        "precision": "float32",
    }

    if status_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict) or existing.get("format") != "qz1-stage4-sleep-status-v1":
            raise ValueError("unsupported Stage-4 sleep status")
        for key, value in (
            ("model_package_manifest_sha256", binding["model_package_manifest_sha256"]),
            ("stage1_base_weights_sha256", base_metadata["checkpoint_sha256"]),
            ("stage1_base_step", int(base_metadata["step"])),
            ("tokenizer_fingerprint", tokenizer.fingerprint),
            ("dataset_fingerprint", dataset_fingerprint),
        ):
            if existing.get(key) != value:
                raise ValueError(f"Stage-4 resume {key} mismatch")
        status = existing
        if state_path.is_symlink() or weights_path.is_symlink():
            raise ValueError("Stage-4 checkpoint and weight files cannot be symlinks")
        if state_path.is_file():
            expected_state_digest = status.get("sleep_state_sha256")
            if (
                not isinstance(expected_state_digest, str)
                or sha256_file(state_path) != expected_state_digest
            ):
                raise ValueError("Stage-4 sleep state SHA-256 mismatch")
            payload = torch.load(state_path, map_location="cpu", weights_only=True)
            if (
                not isinstance(payload, dict)
                or payload.get("format") != "qz1-stage4-sleep-checkpoint-v1"
                or payload.get("dataset_fingerprint") != dataset_fingerprint
                or not isinstance(payload.get("consolidator_state"), dict)
            ):
                raise ValueError("Stage-4 sleep checkpoint schema or dataset fingerprint mismatch")
            consolidator = QZ1SleepConsolidator(model)
            consolidator.load_state_dict(payload["consolidator_state"])
        else:
            raise FileNotFoundError("Stage-4 sleep status exists but sleep_state.pt is missing")
        if weights_path.is_file():
            expected_weights_digest = status.get("consolidated_weights_sha256")
            if (
                not isinstance(expected_weights_digest, str)
                or sha256_file(weights_path) != expected_weights_digest
            ):
                raise ValueError("Stage-4 consolidated model weights SHA-256 mismatch")
            model, tokenizer, model_metadata = load_qz1_model_from_package(
                model_package, weights_path=weights_path
            )
            if tokenizer.fingerprint != status["tokenizer_fingerprint"]:
                raise ValueError("Stage-4 exported model tokenizer mismatch")
            # The Fisher/anchor state is bound to the architecture; load it
            # after replacing the model reference with the consolidated weights.
            consolidator = QZ1SleepConsolidator(model)
            consolidator.load_state_dict(payload["consolidator_state"])
    else:
        consolidator = QZ1SleepConsolidator(model)

    report = consolidator.consolidate(
        replay_batches,
        anchor_batches,
        learning_rate=args.learning_rate,
        max_anchor_increase=args.max_anchor_increase,
        rollback_attempts=args.rollback_attempts,
    )
    if report.accepted:
        weights_digest = export_model_weights(
            model,
            weights_path,
            step=int(base_metadata["step"]),
            tokenizer_fingerprint=tokenizer.fingerprint,
        )
        status["consolidated_weights"] = "consolidated_model_weights.pt"
        status["consolidated_weights_sha256"] = weights_digest
    state_payload = {
        "format": "qz1-stage4-sleep-checkpoint-v1",
        "dataset_fingerprint": dataset_fingerprint,
        "consolidator_state": consolidator.state_dict(),
        "last_report": {
            "accepted": report.accepted,
            "attempts": report.attempts,
            "replay_loss": report.replay_loss,
            "anchor_loss_before": report.anchor_loss_before,
            "anchor_loss_after": report.anchor_loss_after,
            "gradient_norm": report.gradient_norm,
            "learning_rate": report.learning_rate,
            "replay_fingerprint": report.replay_fingerprint,
            "anchor_fingerprint": report.anchor_fingerprint,
        },
    }
    fd, temp_name = tempfile.mkstemp(
        prefix=state_path.name + ".", suffix=".tmp", dir=str(stage4_dir)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(state_payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, state_path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    status.update({
        "status": "sleep_consolidation_accepted" if report.accepted else "sleep_consolidation_rolled_back",
        "last_report": state_payload["last_report"],
        "sleep_state_sha256": sha256_file(state_path),
        "consolidated_weights_sha256": (
            status.get("consolidated_weights_sha256") if report.accepted
            else status.get("consolidated_weights_sha256")
        ),
    })
    if verify_package_integrity(model_package)["status"] != "verified":
        raise RuntimeError("Stage-4 consolidation changed or corrupted the immutable model package")
    status["model_package_integrity"] = "verified"
    status["stage1_base_step"] = int(base_metadata["step"])
    _write_json_atomic(status_path, status)
    print(json.dumps({
        "status": status["status"],
        "device": "cpu",
        "accepted": report.accepted,
        "attempts": report.attempts,
        "anchor_loss_before": report.anchor_loss_before,
        "anchor_loss_after": report.anchor_loss_after,
        "replay_loss": report.replay_loss,
        "sleep_workspace": str(stage4_dir),
        "model_package_unchanged": True,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
