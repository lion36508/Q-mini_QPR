# SPDX-License-Identifier: Apache-2.0
"""Training-owned checkpoints and safe inference-weight exports."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import tempfile

import torch

from qz1.brain_memory_40m import QZ1BrainMemory40M


MODEL_WEIGHTS_FORMAT = "qz1-model-weights-v1"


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


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_model_weights(
    model: QZ1BrainMemory40M,
    path: str | os.PathLike[str],
    *,
    step: int,
    tokenizer_fingerprint: str,
) -> str:
    """Atomically export inference-only state dict, excluding trainer state."""
    if not isinstance(model, QZ1BrainMemory40M):
        raise TypeError("model must be QZ1BrainMemory40M")
    if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
        raise ValueError("step must be a positive integer")
    if (
        not isinstance(tokenizer_fingerprint, str)
        or len(tokenizer_fingerprint) != 64
        or any(c not in "0123456789abcdef" for c in tokenizer_fingerprint)
    ):
        raise ValueError("tokenizer_fingerprint must be a lowercase SHA-256 digest")

    requested = Path(path).expanduser()
    if requested.is_symlink():
        raise ValueError(f"inference weight target cannot be a symlink: {requested}")
    if requested.parent.is_symlink():
        raise ValueError(f"inference weight directory cannot be a symlink: {requested.parent}")
    if requested.exists() and requested.is_dir():
        raise IsADirectoryError(requested)
    target = requested.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": MODEL_WEIGHTS_FORMAT,
        "architecture": "QZ1-Brain-Memory-40M",
        "step": step,
        "model_config": asdict(model.config),
        "parameter_count": model.parameter_count(trainable_only=False),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "model_state": _cpu_tree(model.state_dict()),
    }

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return sha256_file(target)


def validate_training_status(payload: object) -> dict[str, object]:
    """Validate the minimal shape before any training artifact is trusted."""
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "qz1-training-status-v1"
    ):
        raise ValueError("unsupported or malformed training_status.json")
    return payload


__all__ = [
    "MODEL_WEIGHTS_FORMAT",
    "export_model_weights",
    "sha256_file",
    "validate_training_status",
]
