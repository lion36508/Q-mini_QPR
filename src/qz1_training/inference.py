# SPDX-License-Identifier: Apache-2.0
"""Training-side selection and verification of model weights for inference."""

from __future__ import annotations

import json
import math
from pathlib import Path

from qz1.generation_40m import load_qz1_model_from_package

from .checkpoints import sha256_file, validate_training_status


def _resolve_artifact(training_dir: Path, relative: object, expected_digest: object) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("training status is missing an inference-weight path")
    if (
        not isinstance(expected_digest, str)
        or len(expected_digest) != 64
        or any(character not in "0123456789abcdef" for character in expected_digest)
    ):
        raise ValueError("training status has an invalid inference-weight SHA-256")
    root = training_dir.resolve()
    source = (root / relative).resolve()
    try:
        source.relative_to(root)
    except ValueError as exc:
        raise ValueError("inference weights must remain inside the training workspace") from exc
    if not source.is_file():
        raise FileNotFoundError(source)
    if sha256_file(source) != expected_digest:
        raise ValueError("inference-weight SHA-256 does not match training status")
    return source


def load_trained_qz1_model(
    model_package: str | Path,
    training_dir: str | Path,
    *,
    prefer_best: bool = True,
):
    """Load verified weights and validation metadata without mutating model files."""
    model_root = Path(model_package).expanduser().resolve()
    training_root = Path(training_dir).expanduser().resolve()
    if not model_root.is_dir():
        raise FileNotFoundError(model_root)
    if not training_root.is_dir():
        raise FileNotFoundError(training_root)
    if (
        model_root == training_root
        or model_root in training_root.parents
        or training_root in model_root.parents
    ):
        raise ValueError("model package and training workspace must be separate directories")

    workspace_manifest_path = training_root / "workspace.json"
    if not workspace_manifest_path.is_file():
        raise FileNotFoundError(workspace_manifest_path)
    workspace_manifest = json.loads(
        workspace_manifest_path.read_text(encoding="utf-8")
    )
    status_path = training_root / "training_status.json"
    if not status_path.is_file():
        raise FileNotFoundError(status_path)
    status = validate_training_status(json.loads(status_path.read_text(encoding="utf-8")))

    manifest_path = model_root / "manifest.json"
    expected_manifest_digest = status.get("model_package_manifest_sha256")
    actual_manifest_digest = sha256_file(manifest_path)
    if (
        not isinstance(workspace_manifest, dict)
        or workspace_manifest.get("format") != "qz1-training-workspace-v1"
        or workspace_manifest.get("model_package_manifest_sha256") != actual_manifest_digest
        or not isinstance(expected_manifest_digest, str)
        or expected_manifest_digest != actual_manifest_digest
    ):
        raise ValueError("training workspace belongs to a different model package")

    selected_kind = None
    selected_step = None
    selected_loss = None
    source = None
    if prefer_best and status.get("best_model_weights") is not None:
        source = _resolve_artifact(
            training_root,
            status.get("best_model_weights"),
            status.get("best_model_weights_sha256"),
        )
        selected_kind = "best"
        selected_step = status.get("best_model_weights_step")
        candidate = status.get("best_validation_loss")
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, (int, float))
            or not math.isfinite(float(candidate))
        ):
            raise ValueError("best model weights do not have a finite validation loss")
        selected_loss = float(candidate)
    else:
        source = _resolve_artifact(
            training_root,
            status.get("latest_model_weights"),
            status.get("latest_model_weights_sha256"),
        )
        selected_kind = "latest"
        selected_step = status.get("latest_model_weights_step")
        last_validation = status.get("last_validation")
        if (
            isinstance(last_validation, dict)
            and last_validation.get("global_step") == selected_step
            and isinstance(last_validation.get("loss"), (int, float))
            and not isinstance(last_validation.get("loss"), bool)
            and math.isfinite(float(last_validation["loss"]))
        ):
            selected_loss = float(last_validation["loss"])

    if isinstance(selected_step, bool) or not isinstance(selected_step, int) or selected_step <= 0:
        raise ValueError("training status has an invalid model-weight step")
    model, tokenizer, metadata = load_qz1_model_from_package(
        model_root,
        weights_path=source,
    )
    if metadata.get("step") != selected_step:
        raise ValueError("training status step does not match exported model weights")
    metadata.update({
        "validated": selected_loss is not None,
        "validation_loss": selected_loss,
        "training_status": status.get("status"),
        "training_workspace": str(training_root),
        "weights_kind": selected_kind,
    })
    return model, tokenizer, metadata


__all__ = ["load_trained_qz1_model"]
