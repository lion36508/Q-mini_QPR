#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a complete, untrained QZ1 40M Brain+Memory package on CPU."""

from __future__ import annotations

import argparse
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

from qz1.brain_memory_40m import (
    MAXIMUM_PARAMETERS,
    MINIMUM_PARAMETERS,
    TARGET_PARAMETERS,
    build_qz1_40m_model,
)
from qz1.conversation_tokenizer import ByteConversationTokenizer


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tracked_source_files(root: Path) -> list[Path]:
    """Select the complete QZ1 runtime/training source bundle, not datasets or tests."""
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        relative_paths = [
            item.decode("utf-8")
            for item in result.stdout.split(b"\0")
            if item
        ]
    except (OSError, subprocess.CalledProcessError):
        relative_paths = []
        for folder in ("src/qz1", "src/qz1_training", "scripts", "docs"):
            base = root / folder
            if base.exists():
                relative_paths.extend(
                    path.relative_to(root).as_posix()
                    for path in base.rglob("*")
                    if path.is_file()
                )
        relative_paths.extend(
            name for name in (
                "README.md", "LICENSE", "pyproject.toml",
                "CONTRIBUTING.md", "SECURITY.md",
            ) if (root / name).is_file()
        )

    excluded_parts = {".git", ".venv", "__pycache__", "build", "dist", "node_modules"}
    selected: list[Path] = []
    for relative in sorted(set(relative_paths)):
        candidate = Path(relative)
        if any(part in excluded_parts for part in candidate.parts):
            continue
        suffix = candidate.suffix.lower()
        is_model_runtime = relative.startswith("src/qz1/") and suffix in (".py", ".typed")
        is_training_runtime = relative.startswith("src/qz1_training/") and suffix in (".py", ".typed")
        is_qz1_script = relative.startswith("scripts/") and suffix == ".py"
        is_project_docs = relative.startswith("docs/") and suffix in (".md", ".txt")
        is_project_metadata = relative in {
            "README.md", "LICENSE", "pyproject.toml",
            "CONTRIBUTING.md", "SECURITY.md",
        }
        if not (
            is_model_runtime or is_training_runtime or is_qz1_script
            or is_project_docs or is_project_metadata
        ):
            continue
        source = root / candidate
        if source.is_file() and not source.is_symlink():
            selected.append(source)
    if not selected:
        raise RuntimeError("no tracked QZ1 model/training source files were found")
    required = {
        "src/qz1/advanced_brain_40m.py",
        "src/qz1/advanced_generation_40m.py",
        "src/qz1/brain_memory_40m.py",
        "src/qz1_training/workspace.py",
        "src/qz1_training/checkpoints.py",
        "scripts/build_qz1_40m_package.py",
        "scripts/upgrade_qz1_40m_advanced_package.py",
        "scripts/run_qz1_advanced_language_pipeline.py",
        "scripts/train_qz1_advanced_language.py",
        "README.md",
        "LICENSE",
        "pyproject.toml",
    }
    selected_names = {path.relative_to(root).as_posix() for path in selected}
    missing = sorted(required - selected_names)
    if missing:
        raise RuntimeError(
            "QZ1 source snapshot is incomplete; missing required source files: "
            + ", ".join(missing)
        )
    return selected

def _git_revision(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _git_branch(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return result.stdout.strip() or "detached"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _copy_source_snapshot(package: Path) -> list[Path]:
    destination = package / "source_snapshot"
    copied: list[Path] = []
    for source in _tracked_source_files(REPO_ROOT):
        relative = source.relative_to(REPO_ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(target)
    return copied


def _remove_path(path: Path) -> None:
    """Remove a directory tree or file without following symlinks."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def build_package(
    output: Path,
    *,
    seed: int,
    overwrite: bool,
) -> tuple[Path, Path, int]:
    output = output.expanduser().resolve()
    archive = output.parent / f"{output.name}.zip"
    if (output.exists() or archive.exists()) and not overwrite:
        raise FileExistsError(
            f"{output} or {archive} already exists; pass --overwrite to replace it"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output == archive:
        raise ValueError("package directory and ZIP archive paths must be different")

    # Stage on the destination filesystem so final publication uses atomic
    # rename rather than a potentially interrupted multi-hundred-MiB copy.
    temporary_root = Path(tempfile.mkdtemp(
        prefix=f".{output.name}.build-",
        dir=str(output.parent),
    ))
    package = temporary_root / output.name
    package.mkdir(parents=True)
    try:
        # Model initialization is deliberately CPU-only. Hardware is selected
        # later by a separately validated training runtime.
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        model = build_qz1_40m_model(seed=seed)
        if any(parameter.device.type != "cpu" for parameter in model.parameters()):
            raise RuntimeError("model builder must create every model parameter on CPU")
        if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise RuntimeError("initial model package must use FP32 weights")
        parameter_count = model.parameter_count()
        if not MINIMUM_PARAMETERS <= parameter_count <= MAXIMUM_PARAMETERS:
            raise RuntimeError(
                f"40M parameter budget check failed: {parameter_count:,}"
            )

        tokenizer = ByteConversationTokenizer()
        config_payload = {
            "format": "qz1-brain-memory-model-config-v1",
            "architecture": "QZ1-Brain-Memory-40M",
            "build_device": "cpu",
            "initial_weight_dtype": "float32",
            "target_parameters": TARGET_PARAMETERS,
            "actual_parameters": parameter_count,
            "parameter_tolerance": [MINIMUM_PARAMETERS, MAXIMUM_PARAMETERS],
            "model_config": {
                "vocab_size": model.config.vocab_size,
                "model_dim": model.config.model_dim,
                "num_layers": model.config.num_layers,
                "num_heads": model.config.num_heads,
                "key_dim": model.config.key_dim,
                "value_dim": model.config.value_dim,
                "ffn_multiplier": model.config.ffn_multiplier,
                "dropout": model.config.dropout,
                "alpha_max": model.config.alpha_max,
                "alpha_init": model.config.alpha_init,
                "omega_max": model.config.omega_max,
                "debug_checks": model.config.debug_checks,
                "register_count": model.config.register_count,
                "numeric_max_digits": model.config.numeric_max_digits,
                "power_law_poles": model.config.power_law_poles,
                "tie_embeddings": model.config.tie_embeddings,
            },
            "tokenizer": {
                "format": "qz1-byte-conversation-tokenizer-v1",
                "vocab_size": tokenizer.vocab_size,
                "fingerprint": tokenizer.fingerprint,
            },
            "memory": model.component_manifest()["internal_memory"],
            "environment_included": False,
        }
        _write_json(package / "model_config.json", config_payload)
        tokenizer.save(package / "tokenizer.json")

        # This is a model-only initializer: no optimizer, scheduler, RNG,
        # dataset identity, or training cursor is stored in the model artifact.
        checkpoint = {
            "format": "qz1-brain-memory-initial-weights-v1",
            "architecture": "QZ1-Brain-Memory-40M",
            "model_config": config_payload["model_config"],
            "parameter_count": parameter_count,
            "seed": seed,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "model_state": model.state_dict(),
        }
        torch.save(checkpoint, package / "initial_checkpoint.pt")

        (package / "MODEL_CARD.md").write_text(
            "# QZ1 Brain + Internal Memory — 40M\n\n"
            "**Status: initialized, not trained.**\n\n"
            "This package contains one approximately 40-million-parameter "
            "attention-free causal Brain. Its recurrent Block-Cayley-Delta "
            "memory parameters are part of the same model and checkpoint. "
            "The returned per-layer fast-memory values are explicit runtime "
            "state: carry them across chunks in a conversation and reset them "
            "between independent conversations.\n\n"
            "The cognitive controller exposes THINK, CALL_ALU, EMIT and typed "
            "ALU command fields. Exact arithmetic remains a separately "
            "verified runtime/tool operation; the model does not execute code.\n\n"
            "No environment, simulator, Gym dependency, external task rules, "
            "training corpus, or trained weights are included. The tokenizer "
            "is a deterministic 272-token UTF-8 byte-level vocabulary, not a "
            "trained BPE. The model must be trained on licensed, quality-checked "
            "data and independently evaluated before being described as an "
            "intelligent conversational assistant.\n\n"
            "The model has exactly 39,989,240 unique parameters. Its FP32 "
            "weight tensors occupy about 152.5 MiB; BF16/FP16 weight-only storage "
            "would be about 76.3 MiB. The Stage-1 AdamW optimizer stores moments "
            "for the trainable backbone, so a full training checkpoint is roughly "
            "456 MiB before serialization overhead. The fast recurrent state is "
            "about 512 KiB per active conversation in FP32.\n\n"
            "The initial checkpoint is FP32 and was initialized on CPU. The "
            "package includes the complete tracked QZ1 runtime and training source: "
            "src/qz1, src/qz1_training, QZ1 build/training/import scripts, project "
            "metadata and engineering documentation. No datasets, optimizer state, "
            "reports or training checkpoints are bundled. Those mutable training "
            "artifacts live in the separate PyTorch training workspace.\n",
            encoding="utf-8",
        )

        copied = _copy_source_snapshot(package)
        (package / "SOURCE_BUNDLE.md").write_text(
            "# QZ1 Advanced source bundle\\n\\n"
            "This directory contains the complete tracked QZ1 model/runtime source "
            "and the matching training implementation used to build this package.\\n\\n"
            "- `source_snapshot/src/qz1/`: model architecture, inference and runtime modules.\\n"
            "- `source_snapshot/src/qz1_training/`: checkpoint, workspace, data and training support modules.\\n"
            "- `source_snapshot/scripts/`: model builder, advanced integration, chat, data preparation and training entry points.\\n"
            "- `source_snapshot/docs/`: architecture, model and training documentation.\\n"
            "- `source_snapshot/pyproject.toml`: Python package metadata and optional dependencies.\\n\\n"
            "No dataset files, optimizer state, training checkpoints, tests, simulator or "
            "trained weights are included. The two model checkpoints in this package "
            "are initialized FP32 weights, not trained weights.\\n\\n"
            "To work from the source bundle, extract the model ZIP, change into "
            "`source_snapshot/`, and install the appropriate project extras. "
            "Training datasets and mutable checkpoints should be placed in a separate "
            "training workspace, not inside this immutable model package.\\n",
            encoding="utf-8",
        )
        # The manifest lists hashes for every payload file except its own
        # self-referential hash and the checksum file. SHA256SUMS is then
        # generated over all payload files plus manifest.json itself.
        file_hashes = {}
        for path in sorted(item for item in package.rglob("*") if item.is_file()):
            relative = path.relative_to(package).as_posix()
            file_hashes[relative] = _sha256(path)

        manifest = {
            "format": "qz1-model-package-manifest-v1",
            "package_name": "QZ1-Brain-Memory-40M",
            "package_status": "initialized_not_trained",
            "source_repository": "https://github.com/lion36508/Q-mini_QPR",
            "source_revision": _git_revision(REPO_ROOT),
            "source_branch": _git_branch(REPO_ROOT),
            "seed": seed,
            "parameter_count": parameter_count,
            "target_parameter_count": TARGET_PARAMETERS,
            "build_device": "cpu",
            "initial_weight_dtype": "float32",
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "source_snapshot_file_count": len(copied),
            "training_system": {
                "included": False,
                "source_code_included": True,
                "framework": "PyTorch",
                "source_code_location": [
                    "source_snapshot/src/qz1_training",
                    "source_snapshot/scripts",
                ],
                "mutable_training_assets_location": "separate training workspace",
            },
            "source_bundle": {
                "format": "qz1-project-source-snapshot-v1",
                "source_revision": _git_revision(REPO_ROOT),
                "includes": [
                    "src/qz1",
                    "src/qz1_training",
                    "scripts/*.py",
                    "docs/*.md",
                    "README.md",
                    "LICENSE",
                    "pyproject.toml",
                ],
                "includes_training_code": True,
                "includes_datasets": False,
                "includes_optimizer_state": False,
                "includes_training_checkpoints": False,
                "includes_environment_or_simulator": False,
                "includes_tests": False,
            },
            "file_sha256": file_hashes,
            "components": model.component_manifest(),
        }
        _write_json(package / "manifest.json", manifest)

        checksum_files = sorted(
            path for path in package.rglob("*")
            if path.is_file()
            and path.name != "SHA256SUMS"
        )
        sums = "".join(
            f"{_sha256(path)}  {path.relative_to(package).as_posix()}\n"
            for path in checksum_files
        )
        (package / "SHA256SUMS").write_text(sums, encoding="utf-8")

        temporary_archive = temporary_root / archive.name
        with zipfile.ZipFile(
            temporary_archive, "w", compression=zipfile.ZIP_STORED
        ) as bundle:
            for path in sorted(item for item in package.rglob("*") if item.is_file()):
                bundle.write(path, Path(output.name) / path.relative_to(package))

        backup_output = temporary_root / "previous-package"
        backup_archive = temporary_root / "previous-archive.zip"
        output_backed_up = False
        archive_backed_up = False
        try:
            if output.exists() or output.is_symlink():
                if not overwrite:
                    raise FileExistsError(output)
                os.replace(output, backup_output)
                output_backed_up = True
            if archive.exists() or archive.is_symlink():
                if not overwrite:
                    raise FileExistsError(archive)
                os.replace(archive, backup_archive)
                archive_backed_up = True

            os.replace(package, output)
            os.replace(temporary_archive, archive)
        except BaseException:
            # Roll back both publication targets if either atomic rename fails.
            _remove_path(output)
            _remove_path(archive)
            if output_backed_up and backup_output.exists():
                os.replace(backup_output, output)
            if archive_backed_up and backup_archive.exists():
                os.replace(backup_archive, archive)
            raise

        return output, archive, parameter_count
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Create the QZ1 40M Brain+Memory model package on CPU.'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='package directory (default: repository artifacts folder)',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='replace an existing package directory and ZIP archive',
    )
    parser.add_argument('--seed', type=int, default=3407)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    output = args.output or (REPO_ROOT / 'artifacts' / 'QZ1-40M-Model')
    folder, archive, count = build_package(
        output, seed=args.seed, overwrite=args.overwrite
    )
    print(json.dumps({
        'status': 'success',
        'package_status': 'initialized_not_trained',
        'parameter_count': count,
        'package_directory': str(folder),
        'zip_archive': str(archive),
        'checkpoint': str(folder / 'initial_checkpoint.pt'),
        'tokenizer': str(folder / 'tokenizer.json'),
        'source_snapshot': str(folder / 'source_snapshot'),
        'training_data_count': 0,
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
