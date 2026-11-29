#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create a training workspace separate from the immutable QZ1 model package."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qz1.package_integrity import sha256_file


def initialize_workspace(
    output: Path,
    *,
    model_package: Path,
    overwrite: bool = False,
) -> Path:
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be boolean")
    requested = output.expanduser()
    if requested.is_symlink():
        raise ValueError("training workspace target cannot be a symlink")
    target = requested.resolve()
    if target.exists() and not target.is_dir():
        raise NotADirectoryError(target)
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"{target} already exists; pass --overwrite to replace it"
        )
    model_root = model_package.expanduser().resolve()
    if not model_root.is_dir():
        raise FileNotFoundError(model_root)
    if (
        target == model_root
        or target in model_root.parents
        or model_root in target.parents
    ):
        raise ValueError("model package and training workspace must be separate, non-nested directories")
    model_manifest_path = model_root / "manifest.json"
    model_manifest = json.loads(
        model_manifest_path.read_text(encoding="utf-8")
    )
    if not isinstance(model_manifest, dict):
        raise ValueError("model package manifest must be a JSON object")
    training_system = model_manifest.get("training_system")
    components = model_manifest.get("components")
    environment = (
        components.get("environment")
        if isinstance(components, dict) else None
    )
    if (
        model_manifest.get("format") != "qz1-model-package-manifest-v1"
        or model_manifest.get("package_name") != "QZ1-Brain-Memory-40M"
        or model_manifest.get("package_status") != "initialized_not_trained"
        or not isinstance(training_system, dict)
        or training_system.get("included") is not False
        or not isinstance(environment, dict)
        or environment.get("included") is not False
        or model_manifest.get("build_device", "cpu") != "cpu"
        or model_manifest.get("initial_weight_dtype", "float32") != "float32"
    ):
        raise ValueError("model package is not a clean, immutable CPU FP32 QZ1 40M model")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(
        prefix=f".{target.name}.workspace-",
        dir=str(target.parent),
    ))
    staged = staging_root / target.name
    try:
        data_dir = staged / "data"
        data_dir.mkdir(parents=True)
        manifest = {
            "format": "qz1-dataset-manifest-v1",
            "status": "no_training_corpus_supplied",
            "datasets": [],
            "policy": "Only add licensed, provenance-tracked, deduplicated English conversations, independently verified cognitive traces, and disjoint replay/anchor sets.",
        }
        (data_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        workspace_manifest = {
            "format": "qz1-training-workspace-v1",
            "model_package_name": model_manifest["package_name"],
            "model_package_manifest_sha256": sha256_file(model_manifest_path),
            "model_package_revision": model_manifest.get("source_revision"),
            "tokenizer_fingerprint": model_manifest.get("tokenizer_fingerprint"),
            "parameter_count": model_manifest.get("parameter_count"),
            "framework": "PyTorch",
            "device": "cpu",
            "precision": "float32",
        }
        (staged / "workspace.json").write_text(
            json.dumps(workspace_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        config = {
            "format": "qz1-training-config-v1",
            "stage": "stage-1-language-grounding",
            "framework": "PyTorch",
            "device": "cpu",
            "precision": "float32",
            "batch_size": 2,
            "epochs": 1,
            "save_every": 25,
            "chunk_size": 128,
            "max_conversation_tokens": 32768,
            "learning_rate": 0.0003,
            "warmup_steps": 100,
            "min_learning_rate_ratio": 0.1,
            "seed": 3407,
            "shuffle_buffer_size": 1024,
            "cpu_threads": max(1, min(4, os.cpu_count() or 1)),
            "notes": "These are starting defaults, not a quality or throughput guarantee. Adjust only with recorded experiments.",
        }
        (staged / "training_config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (staged / "README.md").write_text(
            "# QZ1 Training Workspace\n\n"
            "This directory is separate from the immutable model package. "
            "It owns licensed datasets, optimizer checkpoints, exported inference "
            "weights, training status and validation reports.\n\n"
            "Place UTF-8 JSONL datasets inside data/. Use train/validation "
            "splits for Stage 1, cognitive_train/cognitive_validation for "
            "Stage 2, and sleep_replay/sleep_anchor for Stage 4. Add one "
            "manifest entry per file with its real source, license, version, "
            "split and SHA-256. Set manifest status to approved only "
            "after verifying provenance, license, privacy and train/validation "
            "deduplication. No example conversations are generated or bundled.\n\n"
            "The model package is read-only during training. All changing files "
            "stay in this workspace.\n",
            encoding="utf-8",
        )
        if target.exists():
            backup = staging_root / "previous-workspace"
            os.replace(target, backup)
            try:
                os.replace(staged, target)
            except BaseException:
                os.replace(backup, target)
                raise
        else:
            os.replace(staged, target)
        return target
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialize a CPU-first QZ1 Stage-1 training workspace."
    )
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    path = initialize_workspace(
        args.output,
        model_package=args.model_package,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "status": "success",
        "training_workspace": str(path),
        "device": "cpu",
        "dataset_status": "no_training_corpus_supplied",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
