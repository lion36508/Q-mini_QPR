#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Safely promote a validated advanced-language checkpoint into the Drive model package."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import torch

from qz1.advanced_brain_40m import load_qz1_advanced_package
from qz1.package_integrity import sha256_file, verify_package_integrity
from qz1.conversation_tokenizer import ByteConversationTokenizer
from qz1_training.workspace import verify_workspace_binding


def _write_json(path: Path, payload: dict[str, object]) -> None:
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


def _backup_path(path: Path, label: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = path.with_name(f"{path.name}.backup-{label}-{stamp}")
    suffix = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.backup-{label}-{stamp}-{suffix}")
        suffix += 1
    return candidate


def _build_hashes(package: Path) -> None:
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = {}
    for path in sorted(item for item in package.rglob("*") if item.is_file()):
        relative = path.relative_to(package).as_posix()
        if relative not in ("manifest.json", "SHA256SUMS"):
            hashes[relative] = sha256_file(path)
    manifest["file_sha256"] = hashes
    _write_json(manifest_path, manifest)
    lines = []
    for path in sorted(item for item in package.rglob("*") if item.is_file() and item.name != "SHA256SUMS"):
        lines.append(f"{sha256_file(path)}  {path.relative_to(package).as_posix()}\n")
    (package / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def _stage_best_checkpoint(training_dir: Path, stage: str) -> tuple[Path, dict[str, object]]:
    status_path = training_dir / f"advanced_{stage}_status.json"
    if status_path.is_symlink() or not status_path.is_file():
        raise FileNotFoundError(f"completed {stage} status is missing: {status_path}")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    expected_format = {
        "cognitive": "qz1-advanced-cognitive-status-v1",
        "replay": "qz1-advanced-replay-status-v1",
    }.get(stage, "qz1-advanced-language-status-v1")
    if (
        not isinstance(status, dict)
        or status.get("format") != expected_format
        or status.get("stage") != stage
        or status.get("status") != "completed"
        or (stage == "replay" and status.get("accepted") is not True)
    ):
        raise ValueError(f"{stage} stage is not marked completed and accepted")
    relative = status.get("best_checkpoint")
    digest = status.get("best_checkpoint_sha256")
    if not isinstance(relative, str) or not relative.startswith("checkpoints/advanced/") or ".." in Path(relative).parts:
        raise ValueError("training status has an unsafe best-checkpoint path")
    candidate = (training_dir / relative).resolve()
    try:
        candidate.relative_to(training_dir.resolve())
    except ValueError as exc:
        raise ValueError("best checkpoint escapes the training workspace") from exc
    if candidate.is_symlink() or not candidate.is_file():
        raise FileNotFoundError(candidate)
    if not isinstance(digest, str) or sha256_file(candidate) != digest:
        raise ValueError("best checkpoint SHA-256 does not match the training status")
    metric_key = "best_validation_loss" if stage in ("pretrain", "conversation") else "best_validation_accuracy"
    metric = status.get(metric_key)
    if (
        isinstance(metric, bool)
        or not isinstance(metric, (int, float))
        or not math.isfinite(float(metric))
        or (stage in ("cognitive", "replay") and not 0.0 <= float(metric) <= 1.0)
        or (stage in ("pretrain", "conversation") and float(metric) < 0.0)
    ):
        raise ValueError(f"{metric_key} is missing or invalid")
    return candidate, status


def _validate_best_checkpoint_step(
    candidate: dict[str, object],
    status: dict[str, object],
) -> int:
    """Allow best-validation weights from an earlier step, never a future step."""
    best_step = candidate.get("step")
    completed_step = status.get("step")
    for name, value in (("best checkpoint step", best_step), ("completed stage step", completed_step)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if best_step > completed_step:
        raise ValueError("best checkpoint step cannot be later than the completed training step")
    return best_step


def _promote(model_dir: Path, training_dir: Path, stage: str) -> dict[str, object]:
    if model_dir.is_symlink() or not model_dir.is_dir():
        raise ValueError("model package must be an existing real directory")
    if training_dir.is_symlink() or not training_dir.is_dir():
        raise ValueError("training workspace must be an existing real directory")
    original_integrity = verify_package_integrity(model_dir)
    binding = verify_workspace_binding(training_dir, model_dir)
    tokenizer = ByteConversationTokenizer.load(model_dir / "tokenizer.json")
    candidate_path, status = _stage_best_checkpoint(training_dir, stage)
    candidate = torch.load(candidate_path, map_location="cpu", weights_only=True)
    model = load_qz1_advanced_package(str(model_dir), device="cpu")
    is_cognitive = stage == "cognitive"
    expected = {
        "format": (
            "qz1-advanced-cognitive-checkpoint-v1"
            if is_cognitive else (
                "qz1-advanced-replay-checkpoint-v1"
                if stage == "replay" else "qz1-advanced-language-checkpoint-v1"
            )
        ),
        "architecture": model.ARCHITECTURE,
        "model_manifest_sha256": binding["model_package_manifest_sha256"],
        "model_parameter_count": model.parameter_count(trainable_only=False),
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "dataset_fingerprint": status.get("dataset_fingerprint"),
    }
    if stage in ("pretrain", "conversation"):
        expected["stage"] = stage
    if not isinstance(candidate, dict):
        raise ValueError("best checkpoint payload is malformed")
    _validate_best_checkpoint_step(candidate, status)
    for key, value in expected.items():
        if candidate.get(key) != value:
            raise ValueError(f"best checkpoint identity mismatch for {key}")
    if not isinstance(candidate.get("model_state"), dict):
        raise ValueError("best checkpoint does not contain model weights")
    model.load_state_dict(candidate["model_state"], strict=True)
    if any(not bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
        raise FloatingPointError("best checkpoint contains NaN or Inf model parameters")

    # Validate one small inference pass before modifying the package.
    probe = torch.tensor([[257, 65, 66, 67, 68]], dtype=torch.long)
    with torch.no_grad():
        run = model.forward_with_memory_state(
            probe, model.initial_memory_state(1, device="cpu")
        )
    if not bool(torch.isfinite(run.output.logits).all()):
        raise FloatingPointError("promoted checkpoint failed the CPU inference probe")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = _backup_path(model_dir, "pre-promotion")
    shutil.copytree(model_dir, backup)
    stage_root = Path(tempfile.mkdtemp(prefix=".qz1-promote-", dir=str(model_dir.parent)))
    staged = stage_root / model_dir.name
    displaced = stage_root / "old-package"
    try:
        shutil.copytree(model_dir, staged)
        initial_path = staged / "advanced_initial_checkpoint.pt"
        initial_payload = torch.load(initial_path, map_location="cpu", weights_only=True)
        if not isinstance(initial_payload, dict) or initial_payload.get("format") != "qz1-advanced-brain-initial-weights-v1":
            raise ValueError("base advanced initialization checkpoint is unsupported")
        manifest_path = staged / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        integration = manifest.get("advanced_integration")
        if not isinstance(integration, dict):
            raise ValueError("advanced integration manifest section is missing")

        previous_active_name = integration.get(
            "active_checkpoint", "advanced_initial_checkpoint.pt"
        )
        if previous_active_name not in (
            "advanced_initial_checkpoint.pt", "advanced_best_checkpoint.pt"
        ):
            raise ValueError("existing active checkpoint path is not allow-listed")
        previous_active_path = model_dir / previous_active_name
        previous_active_payload = torch.load(
            previous_active_path, map_location="cpu", weights_only=True
        )
        previous_metadata = (
            previous_active_payload.get("training_metadata", {})
            if isinstance(previous_active_payload, dict) else {}
        )
        previous_weight_history = (
            previous_metadata.get("history", [])
            if isinstance(previous_metadata, dict) else []
        )
        if not isinstance(previous_weight_history, list) or any(
            not isinstance(row, dict) for row in previous_weight_history
        ):
            raise ValueError("training history in existing active checkpoint is malformed")
        previous_history = integration.get("training_history", previous_weight_history)
        if not isinstance(previous_history, list) or any(
            not isinstance(row, dict) for row in previous_history
        ):
            raise ValueError("advanced training history in manifest is malformed")

        validation_metric_key = (
            "best_validation_loss"
            if stage in ("pretrain", "conversation")
            else "best_validation_accuracy"
        )
        stage_record = {
            "stage": stage,
            "step": candidate["step"],
            validation_metric_key: float(status[validation_metric_key]),
            "device": status.get("device"),
            "precision": status.get("precision"),
            "optimizer": status.get("optimizer"),
            "dataset_fingerprint": candidate["dataset_fingerprint"],
            "training_checkpoint_sha256": sha256_file(candidate_path),
            "promoted_utc": datetime.now(timezone.utc).isoformat(),
        }
        if stage == "cognitive":
            selection_score = status.get("best_validation_selection_score")
            planner_loss = status.get("best_validation_planner_prediction_loss")
            if selection_score is not None:
                if (
                    isinstance(selection_score, bool)
                    or not isinstance(selection_score, (int, float))
                    or not math.isfinite(float(selection_score))
                ):
                    raise ValueError("cognitive validation selection score is invalid")
                stage_record["best_validation_selection_score"] = float(selection_score)
            if planner_loss is not None:
                if (
                    isinstance(planner_loss, bool)
                    or not isinstance(planner_loss, (int, float))
                    or not math.isfinite(float(planner_loss))
                    or float(planner_loss) < 0.0
                ):
                    raise ValueError("cognitive planner validation loss is invalid")
                stage_record["best_validation_planner_prediction_loss"] = float(planner_loss)
                stage_record["planner_training_enabled"] = True
            else:
                stage_record["planner_training_enabled"] = False

        training_history = list(previous_history) + [stage_record]

        promoted_payload = dict(initial_payload)
        promoted_payload["model_state"] = _cpu_tree(candidate["model_state"])
        promoted_payload["training_metadata"] = {
            "history": training_history,
            **stage_record,
        }
        active_path = staged / "advanced_best_checkpoint.pt"
        torch.save(promoted_payload, active_path)

        integration.update({
            "active_checkpoint": "advanced_best_checkpoint.pt",
            "training_status": "trained",
            "trained_stage": stage,
            "trained_step": candidate["step"],
            validation_metric_key: float(status[validation_metric_key]),
            "training_checkpoint_sha256": sha256_file(candidate_path),
            "promoted_utc": stage_record["promoted_utc"],
            "training_history": training_history,
        })
        if stage == "conversation":
            integration["conversation_training_step"] = candidate["step"]
            integration["conversation_validation_loss"] = float(status["best_validation_loss"])
        _write_json(manifest_path, manifest)
        _build_hashes(staged)
        staged_integrity = verify_package_integrity(staged)
        if staged_integrity.get("status") != "verified":
            raise RuntimeError("staged promoted model package failed integrity verification")

        # Verify that the package loader selects the newly promoted checkpoint.
        staged_model = load_qz1_advanced_package(str(staged), device="cpu")
        staged_model.load_state_dict(promoted_payload["model_state"], strict=True)

        workspace_path = training_dir / "workspace.json"
        config_path = training_dir / "training_config.json"
        if workspace_path.is_symlink() or config_path.is_symlink():
            raise ValueError("workspace/configuration files cannot be symlinks")
        workspace_backup = stage_root / "workspace.json.original"
        config_backup = stage_root / "training_config.json.original"
        shutil.copy2(workspace_path, workspace_backup)
        shutil.copy2(config_path, config_backup)

        os.replace(model_dir, displaced)
        try:
            os.replace(staged, model_dir)
            final_integrity = verify_package_integrity(model_dir)
            workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
            workspace["model_package_manifest_sha256"] = final_integrity["manifest_sha256"]
            _write_json(workspace_path, workspace)

            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["model_manifest_sha256"] = final_integrity["manifest_sha256"]
            config["active_checkpoint"] = "advanced_best_checkpoint.pt"
            config["active_checkpoint_sha256"] = sha256_file(model_dir / "advanced_best_checkpoint.pt")
            config["active_training_stage"] = stage
            _write_json(config_path, config)
            verify_workspace_binding(training_dir, model_dir)
        except BaseException:
            if model_dir.exists():
                shutil.rmtree(model_dir)
            os.replace(displaced, model_dir)
            shutil.copy2(workspace_backup, workspace_path)
            shutil.copy2(config_backup, config_path)
            raise

        archive = model_dir.with_suffix(".zip")
        archive_backup = None
        if archive.exists():
            archive_backup = _backup_path(archive, "pre-promotion")
            shutil.copy2(archive, archive_backup)
        temporary_archive = stage_root / archive.name
        try:
            with zipfile.ZipFile(temporary_archive, "w", compression=zipfile.ZIP_STORED) as bundle:
                for item in sorted(path for path in model_dir.rglob("*") if path.is_file()):
                    bundle.write(item, Path(model_dir.name) / item.relative_to(model_dir))
            os.replace(temporary_archive, archive)
        except Exception as exc:
            archive_warning = str(exc)
        else:
            archive_warning = None

        return {
            "status": "promoted",
            "stage": stage,
            "step": candidate["step"],
            validation_metric_key: float(status[validation_metric_key]),
            "model_package": str(model_dir),
            "backup": str(backup),
            "archive_backup": str(archive_backup) if archive_backup else None,
            "model_integrity": final_integrity["status"],
            "manifest_sha256": final_integrity["manifest_sha256"],
            "active_checkpoint": "advanced_best_checkpoint.pt",
            "archive_warning": archive_warning,
            "old_package_integrity": original_integrity["status"],
        }
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("pretrain", "conversation", "cognitive", "replay"), default="conversation")
    args = parser.parse_args()
    result = _promote(
        args.model_package.expanduser().resolve(),
        args.training_dir.expanduser().resolve(),
        args.stage,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
