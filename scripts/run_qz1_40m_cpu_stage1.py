#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build/reuse QZ1 40M and run resumable CPU-only English Stage-1 training.

The model package is immutable. All mutable data, checkpoints and reports stay
in a separate training workspace. OASST1 import/approval is explicit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qz1.package_integrity import verify_package_integrity
from qz1_training.workspace import verify_workspace_binding

TRAIN_FILE = "oasst1-en-train.jsonl"
VALIDATION_FILE = "oasst1-en-validation.jsonl"
DATASET_FILES = (
    (TRAIN_FILE, "train"),
    (VALIDATION_FILE, "validation"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"{label} is missing or is a symlink: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _resolve_disjoint_paths(model_path: Path, training_path: Path) -> tuple[Path, Path]:
    if model_path.is_symlink() or training_path.is_symlink():
        raise ValueError("model package and training workspace cannot be symlinks")
    model_root = model_path.expanduser().resolve()
    training_root = training_path.expanduser().resolve()
    if (
        model_root == training_root
        or model_root in training_root.parents
        or training_root in model_root.parents
    ):
        raise ValueError("model package and training workspace must be separate, non-nested directories")
    return model_root, training_root


def _run(command: list[str], *, env: dict[str, str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def _ensure_model_package(model_root: Path, *, env: dict[str, str]) -> None:
    if not model_root.exists():
        model_root.parent.mkdir(parents=True, exist_ok=True)
        _run([
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_qz1_40m_package.py"),
            "--output",
            str(model_root),
        ], env=env)

    result = verify_package_integrity(model_root)
    if result.get("status") != "verified":
        raise ValueError(f"QZ1 model package integrity check failed: {result}")
    manifest = _read_json_object(model_root / "manifest.json", label="model manifest")
    if (
        manifest.get("format") != "qz1-model-package-manifest-v1"
        or manifest.get("package_name") != "QZ1-Brain-Memory-40M"
        or manifest.get("package_status") != "initialized_not_trained"
        or manifest.get("build_device", "cpu") != "cpu"
        or manifest.get("initial_weight_dtype", "float32") != "float32"
        or manifest.get("training_system", {}).get("included") is not False
        or manifest.get("components", {}).get("environment", {}).get("included") is not False
    ):
        raise ValueError("model package is not the immutable, environment-free CPU FP32 QZ1 40M package")


def _ensure_workspace(training_root: Path, model_root: Path, *, env: dict[str, str]) -> None:
    if not training_root.exists():
        training_root.parent.mkdir(parents=True, exist_ok=True)
        _run([
            sys.executable,
            str(REPO_ROOT / "scripts" / "init_qz1_40m_training_workspace.py"),
            "--model-package",
            str(model_root),
            "--output",
            str(training_root),
        ], env=env)
    verify_workspace_binding(training_root, model_root)


def _approved_oasst1_data(training_root: Path) -> None:
    data_root = training_root / "data"
    if data_root.is_symlink() or not data_root.is_dir():
        raise ValueError("training workspace data/ must exist and cannot be a symlink")
    manifest = _read_json_object(
        data_root / "dataset_manifest.json",
        label="dataset manifest",
    )
    if manifest.get("format") != "qz1-dataset-manifest-v1":
        raise ValueError("unsupported dataset manifest format")
    if manifest.get("status") != "approved":
        raise ValueError(
            "English OASST1 data is not approved. Review the import report, then rerun "
            "with --import-oasst1 --approve-oasst1."
        )
    entries = manifest.get("datasets")
    if not isinstance(entries, list):
        raise ValueError("dataset manifest datasets must be a list")

    for filename, expected_split in DATASET_FILES:
        matches = [
            row for row in entries
            if isinstance(row, dict) and row.get("file") == filename
        ]
        if len(matches) != 1:
            raise ValueError(f"manifest must contain exactly one entry for {filename}")
        entry = matches[0]
        for field in ("source", "license", "version", "sha256"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"{filename} manifest entry requires non-empty {field}")
        if entry.get("split") != expected_split:
            raise ValueError(f"{filename} must have split={expected_split!r}")
        expected_digest = entry["sha256"].lower()
        if (
            len(expected_digest) != 64
            or any(character not in "0123456789abcdef" for character in expected_digest)
        ):
            raise ValueError(f"{filename} has an invalid SHA-256 in the dataset manifest")
        source = data_root / filename
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError(f"approved dataset file is missing or symlinked: {source}")
        if _sha256(source) != expected_digest:
            raise ValueError(f"{filename} SHA-256 does not match the approved dataset manifest")


def _import_oasst1(
    training_root: Path,
    *,
    revision: str,
    overwrite: bool,
    env: dict[str, str],
) -> None:
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "import_oasst1_english.py"),
        "--training-dir",
        str(training_root),
        "--revision",
        revision,
        "--approve",
    ]
    if overwrite:
        command.append("--overwrite")
    _run(command, env=env)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build/reuse QZ1 40M, import approved English OASST1 and train/resume on CPU."
    )
    parser.add_argument(
        "--model-package",
        type=Path,
        default=REPO_ROOT / "artifacts" / "QZ1-40M-Model",
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "QZ1-40M-Training",
    )
    parser.add_argument("--import-oasst1", action="store_true")
    parser.add_argument(
        "--approve-oasst1",
        action="store_true",
        help="explicitly approve the importer's filtered English OASST1 dataset",
    )
    parser.add_argument(
        "--overwrite-import",
        action="store_true",
        help="replace existing OASST1 JSONL files when re-importing",
    )
    parser.add_argument("--revision", default="main")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="optional absolute step limit for a smoke test; omit for configured full epochs",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.approve_oasst1 and not args.import_oasst1:
        raise ValueError("--approve-oasst1 requires --import-oasst1")
    if args.overwrite_import and not args.import_oasst1:
        raise ValueError("--overwrite-import requires --import-oasst1")
    if not isinstance(args.revision, str) or not args.revision.strip():
        raise ValueError("revision must be a non-empty Hugging Face revision")
    for name in ("epochs", "cpu_threads", "save_every", "max_steps"):
        value = getattr(args, name)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer when supplied")

    model_root, training_root = _resolve_disjoint_paths(
        args.model_package, args.training_dir
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TOKENIZERS_PARALLELISM"] = "false"

    _ensure_model_package(model_root, env=env)
    _ensure_workspace(training_root, model_root, env=env)

    data_root = training_root / "data"
    if args.import_oasst1:
        if not args.approve_oasst1:
            raise ValueError(
                "OASST1 import is not automatic: pass --approve-oasst1 after reviewing "
                "the dataset source and its filtering policy."
            )
        train_path = data_root / TRAIN_FILE
        validation_path = data_root / VALIDATION_FILE
        if (train_path.exists() or validation_path.exists()) and not args.overwrite_import:
            manifest = _read_json_object(
                data_root / "dataset_manifest.json",
                label="dataset manifest",
            )
            already_approved = manifest.get("status") == "approved"
            if not (already_approved and train_path.is_file() and validation_path.is_file()):
                raise FileExistsError(
                    "OASST1 output files already exist; use --overwrite-import only "
                    "when you intentionally want to replace them."
                )
        else:
            _import_oasst1(
                training_root,
                revision=args.revision,
                overwrite=args.overwrite_import,
                env=env,
            )

    _approved_oasst1_data(training_root)

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_qz1_40m_conversations.py"),
        "--model-package",
        str(model_root),
        "--training-dir",
        str(training_root),
        "--train-jsonl",
        TRAIN_FILE,
        "--validation-jsonl",
        VALIDATION_FILE,
    ]
    for option, value in (
        ("--epochs", args.epochs),
        ("--cpu-threads", args.cpu_threads),
        ("--save-every", args.save_every),
        ("--max-steps", args.max_steps),
    ):
        if value is not None:
            command.extend((option, str(value)))

    _run(command, env=env)

    status = _read_json_object(
        training_root / "training_status.json",
        label="Stage-1 training status",
    )
    print(json.dumps({
        "status": status.get("status"),
        "global_step": status.get("global_step"),
        "best_validation_loss": status.get("best_validation_loss"),
        "model_package": str(model_root),
        "training_workspace": str(training_root),
        "device": status.get("device", "cpu"),
        "precision": status.get("precision", "float32"),
        "resume_safe": True,
        "model_package_unchanged": True,
    }, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
