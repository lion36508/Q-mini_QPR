#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Safely migrate an existing Drive QZ1 40M package to the integrated advanced brain.

The original initial_checkpoint.pt is retained byte-for-byte. A new advanced
checkpoint wraps those exact base weights and adds initialized memory/planning
adapters. The package and workspace are only switched after CPU verification.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from qz1.brain_memory_40m import QZ1BrainMemory40M
from qz1.v4 import QMiniLDLV4Config
from qz1.advanced_brain_40m import QZ1AdvancedBrain40M
from qz1.package_integrity import sha256_file, verify_package_integrity
from qz1_training.workspace import verify_workspace_binding


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return sha256_file(path)


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _build_hashes(package: Path) -> None:
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload_hashes = {}
    for path in sorted(item for item in package.rglob("*") if item.is_file()):
        relative = path.relative_to(package).as_posix()
        if relative not in ("manifest.json", "SHA256SUMS"):
            payload_hashes[relative] = _sha256(path)
    manifest["file_sha256"] = payload_hashes
    _write_json(manifest_path, manifest)
    files = sorted(
        item for item in package.rglob("*")
        if item.is_file() and item.name != "SHA256SUMS"
    )
    sums = "".join(
        f"{_sha256(path)}  {path.relative_to(package).as_posix()}\n"
        for path in files
    )
    (package / "SHA256SUMS").write_text(sums, encoding="utf-8")


def _update_workspace_binding(training_dir: Path, model_dir: Path) -> None:
    workspace_path = training_dir / "workspace.json"
    if workspace_path.is_symlink() or not workspace_path.is_file():
        raise FileNotFoundError(f"expected existing Drive workspace: {workspace_path}")
    workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
    if not isinstance(workspace, dict) or workspace.get("format") != "qz1-training-workspace-v1":
        raise ValueError("unsupported Drive training workspace format")
    manifest_digest = _sha256(model_dir / "manifest.json")
    workspace["model_package_manifest_sha256"] = manifest_digest
    workspace["advanced_architecture"] = QZ1AdvancedBrain40M.ARCHITECTURE
    workspace["advanced_checkpoint_sha256"] = _sha256(
        model_dir / "advanced_initial_checkpoint.pt"
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="workspace.json.", suffix=".tmp", dir=str(training_dir)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(workspace, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, workspace_path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    verify_workspace_binding(training_dir, model_dir)


def _backup_path(path: Path, suffix: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = path.with_name(f"{path.name}.backup-{suffix}-{stamp}")
    serial = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.backup-{suffix}-{stamp}-{serial}")
        serial += 1
    return candidate


def _create_advanced_checkpoint(
    package: Path,
    training_dir: Path,
    seed: int,
    old_manifest_sha256: str,
) -> dict[str, object]:
    source_checkpoint = package / "initial_checkpoint.pt"
    payload = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "qz1-brain-memory-initial-weights-v1":
        raise ValueError("Drive package does not contain the expected original QZ1 40M initialization")
    if payload.get("architecture") != "QZ1-Brain-Memory-40M":
        raise ValueError("unexpected base architecture; refusing migration")
    tokenizer_fingerprint = payload.get("tokenizer_fingerprint")
    if not isinstance(tokenizer_fingerprint, str) or len(tokenizer_fingerprint) != 64:
        raise ValueError("base checkpoint tokenizer fingerprint is invalid")
    config_payload = payload.get("model_config")
    if not isinstance(config_payload, dict):
        raise ValueError("base checkpoint model_config is missing")

    config = QMiniLDLV4Config(**config_payload)
    base = QZ1BrainMemory40M(config, enforce_40m_budget=False)
    if payload.get("parameter_count") != base.parameter_count(trainable_only=False):
        raise ValueError("base checkpoint parameter count mismatch")

    # If Stage 1 already wrote progress, migrate its last authenticated base
    # weights. Never discard or silently ignore completed optimizer steps.
    base_state = payload["model_state"]
    base_source = source_checkpoint
    base_training_step = 0
    status_path = training_dir / "training_status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if not isinstance(status, dict) or status.get("format") != "qz1-training-status-v1":
            raise ValueError("existing training_status.json has an unsupported format")
        if status.get("model_package_manifest_sha256") != old_manifest_sha256:
            raise ValueError("training status belongs to a different model manifest")
        step = status.get("global_step", 0)
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("training status global_step is invalid")
        if step > 0:
            relative = status.get("latest_checkpoint")
            digest = status.get("latest_checkpoint_sha256")
            if not isinstance(relative, str) or not relative.startswith("checkpoints/") or ".." in Path(relative).parts:
                raise ValueError("training status does not contain a safe latest checkpoint path")
            candidate = (training_dir / relative).resolve()
            try:
                candidate.relative_to(training_dir.resolve())
            except ValueError as exc:
                raise ValueError("latest checkpoint escapes the training workspace") from exc
            if not candidate.is_file() or not isinstance(digest, str) or _sha256(candidate) != digest:
                raise ValueError("latest Stage-1 checkpoint is missing or failed SHA-256 verification")
            trained = torch.load(candidate, map_location="cpu", weights_only=True)
            if (
                not isinstance(trained, dict)
                or trained.get("format") != "qz1-conversation-training-checkpoint-v1"
                or trained.get("model_config") != config_payload
                or trained.get("parameter_count") != base.parameter_count(trainable_only=False)
                or trained.get("tokenizer_fingerprint") != tokenizer_fingerprint
                or trained.get("step") != step
                or not isinstance(trained.get("model_state"), dict)
            ):
                raise ValueError("latest Stage-1 checkpoint does not match the original QZ1 base model")
            base_state = trained["model_state"]
            base_source = candidate
            base_training_step = step
    base.load_state_dict(base_state, strict=True)

    # Only new adapter weights are random. The base Brain is migrated exactly.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        advanced = QZ1AdvancedBrain40M(base)
    advanced.cpu()
    if any(parameter.device.type != "cpu" for parameter in advanced.parameters()):
        raise RuntimeError("advanced package construction must remain CPU-only")
    if any(not torch.isfinite(parameter).all() for parameter in advanced.parameters()):
        raise FloatingPointError("advanced initialization produced NaN or Inf")

    checkpoint = {
        "format": "qz1-advanced-brain-initial-weights-v1",
        "architecture": QZ1AdvancedBrain40M.ARCHITECTURE,
        "base_architecture": "QZ1-Brain-Memory-40M",
        "base_checkpoint_sha256": _sha256(base_source),
        "base_training_step": base_training_step,
        "original_initial_checkpoint_sha256": _sha256(source_checkpoint),
        "base_parameter_count": base.parameter_count(trainable_only=False),
        "advanced_parameter_count": advanced.parameter_count(trainable_only=False),
        "advanced_config": {
            "sparse_banks": advanced.sparse_banks,
            "active_banks": advanced.active_banks,
            "powerlaw_poles": advanced.powerlaw_poles,
            "hopfield_capacity": advanced.hopfield_capacity,
            "latent_steps": advanced.latent_steps,
        },
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "seed_for_new_adapters": seed,
        "model_state": advanced.state_dict(),
    }
    target = package / "advanced_initial_checkpoint.pt"
    torch.save(checkpoint, target)
    config_path = package / "advanced_config.json"
    _write_json(config_path, {
        "format": "qz1-advanced-brain-config-v1",
        "architecture": QZ1AdvancedBrain40M.ARCHITECTURE,
        "base_model_package": "QZ1-Brain-Memory-40M",
        "base_parameter_count": checkpoint["base_parameter_count"],
        "total_parameter_count": checkpoint["advanced_parameter_count"],
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "components": advanced.component_manifest(),
        "training_status": "initialized_not_trained",
        "build_device": "cpu",
        "initial_weight_dtype": "float32",
    })
    return checkpoint


def _integrate_snapshot(package: Path) -> None:
    source = REPO_ROOT / "src" / "qz1" / "advanced_brain_40m.py"
    if not source.is_file():
        raise FileNotFoundError(source)
    target = package / "source_snapshot" / "src" / "qz1" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _write_model_card(package: Path, checkpoint: dict[str, object]) -> None:
    card = package / "ADVANCED_MODEL_CARD.md"
    card.write_text(
        "# QZ1 Brain + Memory — Advanced integrated package\n\n"
        "**Status: initialized, not trained.**\n\n"
        "This upgrade preserves the original QZ1 40M base initialization byte-for-byte "
        "in initial_checkpoint.pt and adds a separate integrated advanced checkpoint. "
        "The advanced graph includes causal four-byte patch features, sparse-bank delta "
        "memory, power-law-inspired multi-pole memory, a Hopfield episodic cache, "
        "bounded bidirectional latent planning, an ACC-style conflict monitor, and "
        "a finite replay buffer.\n\n"
        f"- Original base parameters: {checkpoint['base_parameter_count']:,}\n"
        f"- Advanced total parameters: {checkpoint['advanced_parameter_count']:,}\n"
        "- Base weights: copied from the verified original checkpoint.\n"
        "- New adapter weights: initialized on CPU; not trained.\n"
        "- Runtime memory/cache state: caller-owned and separate from learned weights.\n"
        "- Environment: remains an external adapter; no simulator is embedded.\n"
        "- Byte patches are causal feature adapters; they do not reduce token count.\n"
        "- Replay records do not update weights automatically; consolidation requires an explicit reviewed training run.\n\n"
        "The original package checkpoint and its checksum remain present for rollback and compatibility. "
        "See advanced_config.json for exact component and parameter metadata.\n",
        encoding="utf-8",
    )


def _upgrade_in_place(model_dir: Path, training_dir: Path, seed: int) -> dict[str, object]:
    if model_dir.is_symlink() or not model_dir.is_dir():
        raise ValueError("model package must be an existing real directory")
    if training_dir.is_symlink() or not training_dir.is_dir():
        raise ValueError("training workspace must be an existing real directory")
    if model_dir.resolve() == training_dir.resolve() or model_dir.resolve() in training_dir.resolve().parents or training_dir.resolve() in model_dir.resolve().parents:
        raise ValueError("model package and training workspace must remain separate")

    # Idempotent recovery path: a previous run may have swapped the package
    # successfully but stopped before rebinding workspace.json.
    if (model_dir / "advanced_initial_checkpoint.pt").is_file():
        verify_package_integrity(model_dir)
        _update_workspace_binding(training_dir, model_dir)
        advanced = torch.load(
            model_dir / "advanced_initial_checkpoint.pt",
            map_location="cpu",
            weights_only=True,
        )
        return {
            "status": "already_upgraded",
            "backup": None,
            "base_parameter_count": advanced["base_parameter_count"],
            "advanced_parameter_count": advanced["advanced_parameter_count"],
            "manifest_sha256": _sha256(model_dir / "manifest.json"),
            "workspace_binding": "verified",
        }

    original_integrity = verify_package_integrity(model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("package_status") != "initialized_not_trained":
        raise ValueError(
            "the source package is not an initial model package; this migration only "
            "accepts the verified step-zero package and will not overwrite trained artifacts"
        )

    timestamp_backup = _backup_path(model_dir, "pre-advanced")
    shutil.copytree(model_dir, timestamp_backup)
    stage_root = Path(tempfile.mkdtemp(prefix=".qz1-advanced-stage-", dir=str(model_dir.parent)))
    staged_package = stage_root / model_dir.name
    displaced = stage_root / "original-package"
    try:
        shutil.copytree(model_dir, staged_package)
        checkpoint = _create_advanced_checkpoint(
            staged_package, training_dir, seed, _sha256(model_dir / "manifest.json")
        )
        _integrate_snapshot(staged_package)
        _write_model_card(staged_package, checkpoint)

        staged_manifest = json.loads((staged_package / "manifest.json").read_text(encoding="utf-8"))
        staged_manifest["advanced_integration"] = {
            "architecture": QZ1AdvancedBrain40M.ARCHITECTURE,
            "checkpoint": "advanced_initial_checkpoint.pt",
            "base_checkpoint_preserved": True,
            "base_checkpoint_sha256": checkpoint["base_checkpoint_sha256"],
            "base_parameter_count": checkpoint["base_parameter_count"],
            "advanced_parameter_count": checkpoint["advanced_parameter_count"],
            "training_status": "initialized_not_trained",
            "build_device": "cpu",
            "integrated_components": checkpoint["advanced_config"],
        }
        staged_manifest["source_revision"] = _git_revision()
        staged_manifest["source_snapshot_file_count"] = sum(
            1 for item in (staged_package / "source_snapshot").rglob("*") if item.is_file()
        )
        _write_json(staged_package / "manifest.json", staged_manifest)
        _build_hashes(staged_package)
        staged_integrity = verify_package_integrity(staged_package)
        if staged_integrity.get("status") != "verified":
            raise RuntimeError("staged advanced package failed integrity verification")

        os.replace(model_dir, displaced)
        try:
            os.replace(staged_package, model_dir)
        except BaseException:
            os.replace(displaced, model_dir)
            raise

        # Rebind only after the new immutable package is live and verified.
        final_integrity = verify_package_integrity(model_dir)
        _update_workspace_binding(training_dir, model_dir)

        # Preserve and refresh the optional ZIP release. Directory package is
        # authoritative; the old archive is backed up before replacement.
        archive = model_dir.with_suffix(".zip")
        archive_backup = None
        if archive.exists():
            archive_backup = _backup_path(archive, "pre-advanced")
            shutil.copy2(archive, archive_backup)
        temp_archive = stage_root / archive.name
        with zipfile.ZipFile(temp_archive, "w", compression=zipfile.ZIP_STORED) as bundle:
            for item in sorted(path for path in model_dir.rglob("*") if path.is_file()):
                bundle.write(item, Path(model_dir.name) / item.relative_to(model_dir))
        os.replace(temp_archive, archive)

        return {
            "status": "upgraded",
            "backup": str(timestamp_backup),
            "archive_backup": str(archive_backup) if archive_backup else None,
            "base_parameter_count": checkpoint["base_parameter_count"],
            "advanced_parameter_count": checkpoint["advanced_parameter_count"],
            "base_checkpoint_sha256": checkpoint["base_checkpoint_sha256"],
            "new_manifest_sha256": final_integrity["manifest_sha256"],
            "model_integrity": "verified",
            "workspace_binding": "verified",
            "old_package_integrity": original_integrity["status"],
            "training_started": False,
        }
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=9401)
    args = parser.parse_args()
    if isinstance(args.seed, bool):
        raise ValueError("seed must be an integer")
    result = _upgrade_in_place(
        args.model_package.expanduser().resolve(),
        args.training_dir.expanduser().resolve(),
        args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
