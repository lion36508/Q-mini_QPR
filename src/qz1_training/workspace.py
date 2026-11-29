# SPDX-License-Identifier: Apache-2.0
"""Workspace-to-model identity contract for the separate PyTorch trainer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_workspace_binding(
    training_dir: str | Path,
    model_package: str | Path,
) -> dict[str, Any]:
    """Fail closed unless a workspace belongs to this exact immutable model."""
    training_root = Path(training_dir).expanduser().resolve()
    model_root = Path(model_package).expanduser().resolve()
    if not training_root.is_dir():
        raise FileNotFoundError(training_root)
    if not model_root.is_dir():
        raise FileNotFoundError(model_root)
    if (
        training_root == model_root
        or training_root in model_root.parents
        or model_root in training_root.parents
    ):
        raise ValueError(
            "model package and training workspace must be separate, non-nested directories"
        )

    workspace_path = training_root / "workspace.json"
    model_manifest_path = model_root / "manifest.json"
    if workspace_path.is_symlink() or not workspace_path.is_file():
        raise FileNotFoundError(workspace_path)
    if model_manifest_path.is_symlink() or not model_manifest_path.is_file():
        raise FileNotFoundError(model_manifest_path)

    workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
    model = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict):
        raise ValueError("model package manifest must be a JSON object")
    training_system = model.get("training_system")
    components = model.get("components")
    environment = (
        components.get("environment")
        if isinstance(components, dict) else None
    )
    if (
        model.get("format") != "qz1-model-package-manifest-v1"
        or model.get("package_name") != "QZ1-Brain-Memory-40M"
        or model.get("package_status") != "initialized_not_trained"
        or not isinstance(training_system, dict)
        or training_system.get("included") is not False
        or not isinstance(environment, dict)
        or environment.get("included") is not False
        or model.get("build_device", "cpu") != "cpu"
        or model.get("initial_weight_dtype", "float32") != "float32"
    ):
        raise ValueError("model package is not a valid immutable CPU FP32 QZ1 40M package")

    digest = sha256_file(model_manifest_path)
    if (
        not isinstance(workspace, dict)
        or workspace.get("format") != "qz1-training-workspace-v1"
        or workspace.get("framework") != "PyTorch"
        or workspace.get("device") != "cpu"
        or workspace.get("precision") != "float32"
        or workspace.get("model_package_name") != model.get("package_name")
        or workspace.get("model_package_manifest_sha256") != digest
        or workspace.get("tokenizer_fingerprint") != model.get("tokenizer_fingerprint")
        or workspace.get("parameter_count") != model.get("parameter_count")
    ):
        raise ValueError(
            "training workspace is not bound to this immutable CPU PyTorch model package"
        )
    return {
        "model_package_manifest_sha256": digest,
        "tokenizer_fingerprint": model["tokenizer_fingerprint"],
        "parameter_count": model["parameter_count"],
        "model_package_revision": model.get("source_revision"),
    }


__all__ = ["verify_workspace_binding"]
