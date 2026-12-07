#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device-flexible neural training for the integrated QZ1 Advanced Brain (CUDA preferred, CPU fallback).

Stage 'pretrain' consumes a reviewed raw UTF-8 byte stream prepared by
prepare_qz1_english_pretraining.py. Stage 'conversation' consumes approved
English OASST1 JSONL through the existing provenance and split-audit pipeline.
All data loading, validation, checkpoint hashing and filesystem work run on
CPU; neural forward/backward and optimizer updates use the selected device.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import torch
from torch import Tensor
from torch.nn import functional as F

from qz1.advanced_brain_40m import load_qz1_advanced_package
from qz1.conversation_tokenizer import ByteConversationTokenizer, IGNORE_INDEX
from qz1_training.conversation_data import (
    collate_conversations,
    iter_conversation_jsonl,
)
from qz1.muon_5sym import Muon5Sym
from qz1.package_integrity import sha256_file
from qz1_training.workspace import (
    ensure_workspace_directory,
    verify_workspace_binding,
    workspace_file_path,
)

from train_qz1_40m_conversations import (
    audit_conversation_splits,
    iter_batches,
    resolve_approved_dataset,
)


def _canonical_json_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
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


def _atomic_torch_save(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(_cpu_tree(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return sha256_file(path)


def _cpu_tree(value):
    if isinstance(value, Tensor):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    return value


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError("device must be auto, cuda or cpu; TPU requires a separate torch_xla backend")
def _select_precision(device: torch.device, requested: str) -> tuple[str, torch.dtype | None]:
    if device.type != "cuda":
        if requested not in ("auto", "fp32"):
            raise ValueError("BF16/FP16 autocast is only enabled for CUDA in this trainer")
        return "float32", None
    if requested == "auto":
        if torch.cuda.is_bf16_supported():
            return "bfloat16", torch.bfloat16
        return "float16", torch.float16
    if requested == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("this CUDA device does not support BF16")
        return "bfloat16", torch.bfloat16
    if requested == "fp16":
        return "float16", torch.float16
    if requested == "fp32":
        return "float32", None
    raise ValueError("precision must be auto, bf16, fp16 or fp32")


def _autocast(device: torch.device, precision_dtype: torch.dtype | None):
    if device.type != "cuda" or precision_dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=precision_dtype)


def _build_optimizer(model, name: str, lr: float, weight_decay: float):
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    groups_muon = []
    groups_adamw = []
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        is_embedding = "embedding" in name or "lm_head" in name
        if parameter.ndim == 2 and min(parameter.shape) >= 2 and not is_embedding:
            groups_muon.append(parameter)
        else:
            groups_adamw.append(parameter)
    groups = []
    if groups_muon:
        groups.append({"params": groups_muon, "kind": "muon"})
    if groups_adamw:
        groups.append({"params": groups_adamw, "kind": "adamw"})
    return Muon5Sym(
        groups, lr=lr, momentum=0.95, betas=(0.9, 0.999),
        weight_decay=weight_decay,
    )


def _loss_for_batch(model, batch: dict[str, Tensor], *, device: torch.device, chunk_size: int, precision_dtype: torch.dtype | None):
    input_ids = batch["input_ids"].to(device=device, dtype=torch.long, non_blocking=True)
    labels = batch["labels"].to(device=device, dtype=torch.long, non_blocking=True)
    mask = batch["attention_mask"].to(device=device, dtype=torch.bool, non_blocking=True)
    if input_ids.ndim != 2 or input_ids.shape != labels.shape or input_ids.shape != mask.shape:
        raise ValueError("input_ids, labels and attention_mask must share [batch,time] shape")
    if input_ids.shape[0] <= 0 or input_ids.shape[1] < 2:
        raise ValueError("training batch needs a non-empty batch and at least two tokens")
    if not bool(mask.any(dim=1).all()):
        raise ValueError("each conversation row must contain at least one non-padding token")
    if bool((input_ids < 0).any()) or bool((input_ids >= 272).any()):
        raise ValueError("input_ids contain token IDs outside the QZ1 vocabulary")
    if bool((mask.logical_not() & labels.ne(IGNORE_INDEX)).any()):
        raise ValueError("padded label positions must use ignore_index")

    model_state = model.initial_memory_state(input_ids.shape[0], device=device)
    total_loss_sum = None
    total_targets = 0
    previous_logits = None
    previous_mask = None
    sequence_length = input_ids.shape[1]
    for start in range(0, sequence_length, chunk_size):
        end = min(sequence_length, start + chunk_size)
        ids = input_ids[:, start:end]
        chunk_labels = labels[:, start:end]
        chunk_mask = mask[:, start:end]
        if not bool(chunk_mask.any(dim=1).all()):
            raise ValueError(
                "a conversation row becomes empty in a later chunk; use batch_size=1 "
                "for variable-length conversation fine-tuning"
            )
        with _autocast(device, precision_dtype):
            run = model.forward_with_memory_state(
                ids, model_state, attention_mask=chunk_mask
            )
        logits = run.output.logits
        if end - start > 1:
            targets = chunk_labels[:, 1:]
            valid = chunk_mask[:, :-1] & chunk_mask[:, 1:] & targets.ne(IGNORE_INDEX)
            selected = targets.masked_fill(~valid, IGNORE_INDEX)
            count = int(valid.sum().item())
            if count:
                current_sum = F.cross_entropy(
                    logits[:, :-1, :].float().contiguous().reshape(-1, logits.shape[-1]),
                    selected.contiguous().reshape(-1),
                    ignore_index=IGNORE_INDEX,
                    reduction="sum",
                )
                total_loss_sum = current_sum if total_loss_sum is None else total_loss_sum + current_sum
                total_targets += count

        if previous_logits is not None:
            boundary_targets = labels[:, start]
            boundary_valid = previous_mask & chunk_mask[:, 0] & boundary_targets.ne(IGNORE_INDEX)
            boundary_count = int(boundary_valid.sum().item())
            if boundary_count:
                selected_boundary = boundary_targets.masked_fill(
                    ~boundary_valid, IGNORE_INDEX
                )
                boundary_sum = F.cross_entropy(
                    previous_logits[:, -1, :].float(),
                    selected_boundary,
                    ignore_index=IGNORE_INDEX,
                    reduction="sum",
                )
                total_loss_sum = boundary_sum if total_loss_sum is None else total_loss_sum + boundary_sum
                total_targets += boundary_count

        previous_logits = logits[:, -1:, :]
        previous_mask = chunk_mask[:, -1]
        model_state = run.memory_state.detach()

    if total_loss_sum is None or total_targets <= 0:
        raise ValueError("batch contains no supervised next-token targets")
    return total_loss_sum / float(total_targets), total_targets


class ByteTokenStream:
    def __init__(self, path: Path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size < 513:
            raise ValueError(f"token stream must contain at least 513 bytes: {path}")
        self.handle = path.open("rb")
        self.mapping = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
        self.length = len(self.mapping)
        if self.length < 513:
            self.close()
            raise ValueError(f"token stream must contain at least 513 bytes: {path}")

    def sample(self, *, batch_size: int, sequence_length: int, rng: random.Random, device: torch.device):
        rows = []
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 2:
            raise ValueError("sequence_length must be an integer >= 2")
        if sequence_length > self.length:
            raise ValueError("sequence_length exceeds the available pretraining byte stream")
        max_start = self.length - sequence_length
        for _ in range(batch_size):
            start = rng.randrange(max_start + 1)
            rows.append(list(self.mapping[start:start + sequence_length]))
        ids = torch.tensor(rows, dtype=torch.long, device="cpu")
        batch = {
            "input_ids": ids,
            "labels": ids.clone(),
            "attention_mask": torch.ones_like(ids, dtype=torch.bool),
        }
        return batch

    def close(self):
        mapping = getattr(self, "mapping", None)
        if mapping is not None:
            mapping.close()
            self.mapping = None
        handle = getattr(self, "handle", None)
        if handle is not None:
            handle.close()
            self.handle = None


def _pretraining_data(training_dir: Path):
    data_root = training_dir / "data" / "english_pretraining"
    if data_root.is_symlink() or not data_root.is_dir():
        raise ValueError("English pretraining data directory must be a real existing directory")
    manifest_path = data_root / "pretraining_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError(f"pretraining manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != "qz1-byte-pretraining-manifest-v1":
        raise ValueError("unsupported English pretraining manifest")
    if manifest.get("status") != "approved":
        raise ValueError("English pretraining manifest must be approved after source/license review")
    for field in ("source", "license", "revision", "train_sha256", "validation_sha256"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"pretraining manifest requires {field}")
    if (
        manifest.get("token_unit") != "utf8_byte"
        or manifest.get("vocab_size") != 272
        or "raw byte" not in str(manifest.get("encoding", "")).lower()
    ):
        raise ValueError(
            "QZ1 Stage-0 requires raw UTF-8 byte tokens (token_unit=utf8_byte, vocab_size=272)"
        )
    if manifest["train_sha256"] == manifest["validation_sha256"]:
        raise ValueError("pretraining train and validation streams must be different")
    paths = {}
    for field, expected_name, digest_field, token_field in (
        ("train_file", "train.bin", "train_sha256", "train_tokens"),
        ("validation_file", "validation.bin", "validation_sha256", "validation_tokens"),
    ):
        relative = manifest.get(field)
        if relative != expected_name:
            raise ValueError(f"pretraining {field} must be exactly {expected_name!r}")
        candidate = data_root / expected_name
        if candidate.is_symlink():
            raise ValueError(f"pretraining token file cannot be a symlink: {expected_name}")
        path = candidate.resolve()
        try:
            path.relative_to(data_root.resolve())
        except ValueError as exc:
            raise ValueError("pretraining token file escapes its data directory") from exc
        token_count = manifest.get(token_field)
        if (
            not path.is_file()
            or sha256_file(path) != manifest[digest_field]
            or isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count != path.stat().st_size
            or token_count < 513
        ):
            raise ValueError(f"pretraining token file failed SHA-256 or byte count: {expected_name}")
        paths[field] = path
    fingerprint = _canonical_json_digest({
        "manifest_sha256": sha256_file(manifest_path),
        "train_sha256": manifest["train_sha256"],
        "validation_sha256": manifest["validation_sha256"],
        "source": manifest["source"],
        "license": manifest["license"],
        "revision": manifest["revision"],
        "token_unit": manifest["token_unit"],
        "vocab_size": manifest["vocab_size"],
    })
    return paths["train_file"], paths["validation_file"], fingerprint, manifest

def _conversation_data(training_dir: Path, tokenizer: ByteConversationTokenizer):
    from qz1_training.conversation_audit import resolve_approved_conversation_splits

    (
        train_path,
        validation_path,
        train_digest,
        validation_digest,
        split_counts,
    ) = resolve_approved_conversation_splits(training_dir)
    fingerprint = _canonical_json_digest({
        "train_sha256": train_digest,
        "validation_sha256": validation_digest,
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "split_counts": split_counts,
    })
    return train_path, validation_path, fingerprint, split_counts


def _make_conversation_batches(path: Path, tokenizer, *, batch_size: int, shuffle_seed: int | None, max_tokens: int):
    return iter_batches(
        path, tokenizer, batch_size,
        shuffle_seed=shuffle_seed,
        shuffle_buffer_size=512,
        max_conversation_tokens=max_tokens,
    )


def _sync_cpu_evaluator(training_model, evaluation_model) -> None:
    """Copy trained weights to a CPU-only evaluator for validation probes."""
    state = {
        name: value.detach().to(device="cpu")
        if isinstance(value, Tensor) else value
        for name, value in training_model.state_dict().items()
    }
    evaluation_model.load_state_dict(state, strict=True)
    evaluation_model.eval()


def _reservoir_sample(items, sample_size: int, rng: random.Random):
    """Choose a deterministic, bounded-memory uniform sample from a full stream."""
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
        raise ValueError("sample_size must be a positive integer")
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an instance of random.Random")
    reservoir = []
    for seen, item in enumerate(items, start=1):
        if len(reservoir) < sample_size:
            reservoir.append(item)
            continue
        slot = rng.randrange(seen)
        if slot < sample_size:
            reservoir[slot] = item
    return reservoir


def _sample_validation_conversations(
    validation_file: Path,
    tokenizer: ByteConversationTokenizer,
    *,
    sample_size: int,
    rng: random.Random,
):
    """Sample across the complete validation JSONL, not just its first rows."""
    examples = iter_conversation_jsonl(
        validation_file,
        tokenizer,
        assistant_only_loss=True,
        max_conversation_tokens=32_768,
    )
    return _reservoir_sample(examples, sample_size, rng)


def _validate(
    model,
    stage: str,
    *,
    device: torch.device,
    precision_dtype: torch.dtype | None,
    chunk_size: int,
    eval_batches: int,
    train_dir: Path,
    tokenizer: ByteConversationTokenizer,
    validation_file: Path,
    rng: random.Random,
    sequence_length: int,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    target_count = 0
    try:
        with torch.no_grad():
            if stage == "pretrain":
                stream = ByteTokenStream(validation_file)
                try:
                    for _ in range(eval_batches):
                        batch = stream.sample(
                            batch_size=1, sequence_length=sequence_length,
                            rng=rng, device=device,
                        )
                        loss, count = _loss_for_batch(
                            model, batch, device=device, chunk_size=chunk_size,
                            precision_dtype=precision_dtype,
                        )
                        loss_sum += float(loss.detach().cpu()) * count
                        target_count += count
                finally:
                    stream.close()
            else:
                # Reservoir sampling scans the complete held-out split while
                # retaining only eval_batches examples. This avoids the old
                # prefix bias from validating only the first N JSONL rows.
                sampled = _sample_validation_conversations(
                    validation_file,
                    tokenizer,
                    sample_size=eval_batches,
                    rng=rng,
                )
                for example in sampled:
                    batch = collate_conversations([example])
                    loss, count = _loss_for_batch(
                        model, batch, device=device, chunk_size=chunk_size,
                        precision_dtype=precision_dtype,
                    )
                    loss_sum += float(loss.detach().cpu()) * count
                    target_count += count
    finally:
        model.train()
    if target_count <= 0:
        raise ValueError("validation split produced no supervised tokens")
    average = loss_sum / target_count
    if not math.isfinite(average):
        raise FloatingPointError("validation loss is not finite")
    perplexity = math.exp(min(average, 80.0))
    return {"loss": average, "perplexity": perplexity, "tokens": float(target_count)}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("pretrain", "conversation"), required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--optimizer", choices=("muon5sym", "adamw"), default="muon5sym")
    parser.add_argument("--steps", type=int, default=1000, help="absolute target optimizer step; resume continues up to this value")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-conversation-tokens", type=int, default=32768)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-pretrain-init", action="store_true", help="do not initialize conversation fine-tuning from the best Stage-0 pretraining checkpoint")
    return parser.parse_args()


def _lr_for_step(step: int, *, total_steps: int, warmup_steps: int, base_lr: float):
    if warmup_steps and step <= warmup_steps:
        return base_lr * step / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return base_lr * 0.1 + base_lr * 0.9 * (0.5 * (1.0 + math.cos(math.pi * progress)))


def main() -> int:
    args = _parse_args()
    for name in ("steps", "batch_size", "sequence_length", "chunk_size", "save_every", "eval_every", "eval_batches", "max_conversation_tokens"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if args.sequence_length < 2 or args.chunk_size < 2:
        raise ValueError("sequence_length and chunk_size must be at least 2")
    if args.stage == "conversation" and args.batch_size != 1:
        raise ValueError("conversation fine-tuning currently requires --batch-size 1 to preserve non-empty rows in every recurrent chunk")
    for name in ("learning_rate", "weight_decay", "grad_clip"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite numeric")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.grad_clip <= 0 or args.warmup_steps < 0:
        raise ValueError("optimizer and warmup configuration is invalid")

    model_dir = args.model_package.expanduser().resolve()
    training_dir = args.training_dir.expanduser().resolve()
    binding = verify_workspace_binding(training_dir, model_dir)
    config = json.loads(workspace_file_path(training_dir, "training_config.json").read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or config.get("format") != "qz1-advanced-training-config-v1"
        or config.get("model_manifest_sha256") != binding["model_package_manifest_sha256"]
    ):
        raise ValueError("training workspace is not configured for this exact advanced model")

    device = _select_device(args.device)
    precision_name, precision_dtype = _select_precision(device, args.precision)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = load_qz1_advanced_package(str(model_dir), device=device)
    # Validation stays on CPU; the CUDA-resident model is reserved for
    # training forward/backward and optimizer updates.
    cpu_evaluation_model = load_qz1_advanced_package(str(model_dir), device="cpu")
    tokenizer = ByteConversationTokenizer.load(model_dir / "tokenizer.json")
    if args.stage == "pretrain":
        train_file, validation_file, dataset_fingerprint, dataset_info = _pretraining_data(training_dir)
        train_stream = ByteTokenStream(train_file)
        validation_stream = None
        train_iterator = None
    else:
        train_file, validation_file, dataset_fingerprint, dataset_info = _conversation_data(training_dir, tokenizer)
        train_stream = None
        validation_stream = None
        train_iterator = None

    initialized_from_stage = None
    pretrain_best_path = workspace_file_path(
        training_dir, "checkpoints/advanced/pretrain-best.pt"
    )
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    integration = manifest.get("advanced_integration")
    promoted_history = (
        integration.get("training_history", [])
        if isinstance(integration, dict) else []
    )
    if not isinstance(promoted_history, list) or any(
        not isinstance(item, dict) for item in promoted_history
    ):
        raise ValueError("advanced model training history is malformed")
    pretrain_already_promoted = any(
        item.get("stage") == "pretrain" for item in promoted_history
    )
    if (
        args.stage == "conversation"
        and not args.resume
        and not args.no_pretrain_init
        and pretrain_already_promoted
    ):
        initialized_from_stage = "pretrain_promoted"
    elif (
        args.stage == "conversation"
        and not args.resume
        and not args.no_pretrain_init
        and pretrain_best_path.is_file()
    ):
        pretrain_payload = torch.load(
            pretrain_best_path, map_location="cpu", weights_only=True
        )
        if (
            not isinstance(pretrain_payload, dict)
            or pretrain_payload.get("format") != "qz1-advanced-language-checkpoint-v1"
            or pretrain_payload.get("stage") != "pretrain"
            or pretrain_payload.get("architecture") != model.ARCHITECTURE
            or pretrain_payload.get("model_manifest_sha256") != binding["model_package_manifest_sha256"]
            or pretrain_payload.get("model_parameter_count") != model.parameter_count(trainable_only=False)
            or pretrain_payload.get("tokenizer_fingerprint") != tokenizer.fingerprint
        ):
            raise ValueError("best Stage-0 pretraining checkpoint does not match the advanced Brain")
        model.load_state_dict(pretrain_payload["model_state"], strict=True)
        initialized_from_stage = "pretrain"
    elif (
        args.stage == "conversation"
        and not args.resume
        and not args.no_pretrain_init
    ):
        raise FileNotFoundError(
            "best Stage-0 pretraining checkpoint is missing; finish Stage 0 first "
            "or explicitly pass --no-pretrain-init to skip pretraining initialization"
        )
    optimizer = _build_optimizer(model, args.optimizer, args.learning_rate, args.weight_decay)
    use_scaler = device.type == "cuda" and precision_dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    checkpoint_dir = ensure_workspace_directory(training_dir, "checkpoints/advanced")
    report_dir = ensure_workspace_directory(training_dir, "reports/advanced")
    checkpoint_path = checkpoint_dir / f"{args.stage}-latest.pt"
    best_checkpoint_path = checkpoint_dir / f"{args.stage}-best.pt"
    status_path = workspace_file_path(training_dir, f"advanced_{args.stage}_status.json")
    history_path = workspace_file_path(training_dir, f"reports/advanced/{args.stage}-metrics.jsonl")

    step = 0
    epoch = 0
    batch_index = 0
    best_validation_loss = float("inf")
    rng = random.Random(args.seed)
    if args.resume and status_path.exists() and not checkpoint_path.is_file():
        raise FileNotFoundError("advanced training status exists but the matching checkpoint is missing")
    if not args.resume and any(path.exists() for path in (checkpoint_path, best_checkpoint_path, status_path)):
        raise FileExistsError("advanced stage checkpoints already exist; pass --resume or archive the old stage first")
    if args.resume and checkpoint_path.is_file():
        if checkpoint_path.is_symlink() or status_path.is_symlink() or not status_path.is_file():
            raise ValueError("advanced resume requires regular checkpoint and status files")
        saved_status = json.loads(status_path.read_text(encoding="utf-8"))
        if (
            not isinstance(saved_status, dict)
            or saved_status.get("format") != "qz1-advanced-language-status-v1"
            or saved_status.get("stage") != args.stage
            or saved_status.get("checkpoint_sha256") != sha256_file(checkpoint_path)
        ):
            raise ValueError("advanced checkpoint SHA-256/status validation failed")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        expected = {
            "format": "qz1-advanced-language-checkpoint-v1",
            "stage": args.stage,
            "architecture": model.ARCHITECTURE,
            "model_manifest_sha256": binding["model_package_manifest_sha256"],
            "model_parameter_count": model.parameter_count(trainable_only=False),
            "dataset_fingerprint": dataset_fingerprint,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "optimizer": args.optimizer,
            "precision": precision_name,
        }
        for key, value in expected.items():
            if checkpoint.get(key) != value:
                raise ValueError(f"checkpoint identity mismatch for {key}")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scaler.is_enabled() and isinstance(checkpoint.get("scaler_state"), dict):
            scaler.load_state_dict(checkpoint["scaler_state"])
        step = int(checkpoint["step"])
        epoch = int(checkpoint.get("epoch", 0))
        batch_index = int(checkpoint.get("batch_index", 0))
        initialized_from_stage = checkpoint.get("initialized_from_stage")
        best_validation_loss = float(checkpoint.get("best_validation_loss", float("inf")))
        rng.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng"):
            states = checkpoint["cuda_rng"]
            if len(states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([item.cpu() for item in states])

    model.train()
    if args.stage == "conversation":
        train_iterator = _make_conversation_batches(
            train_file, tokenizer, batch_size=1,
            shuffle_seed=args.seed + epoch, max_tokens=args.max_conversation_tokens,
        )
        for _ in range(batch_index):
            try:
                next(train_iterator)
            except StopIteration:
                raise ValueError("saved conversation data cursor exceeds the deterministic epoch")
    if args.stage == "pretrain":
        train_stream = ByteTokenStream(train_file)

    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        if args.stage == "pretrain":
            batch = train_stream.sample(
                batch_size=args.batch_size, sequence_length=args.sequence_length,
                rng=rng, device=device,
            )
        else:
            try:
                batch = next(train_iterator)
            except StopIteration:
                epoch += 1
                batch_index = 0
                train_iterator = _make_conversation_batches(
                    train_file, tokenizer, batch_size=1,
                    shuffle_seed=args.seed + epoch,
                    max_tokens=args.max_conversation_tokens,
                )
                batch = next(train_iterator)

        loss, target_count = _loss_for_batch(
            model, batch, device=device, chunk_size=args.chunk_size,
            precision_dtype=precision_dtype,
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite {args.stage} loss at step {step + 1}")
        scheduled_lr = _lr_for_step(
            step + 1, total_steps=args.steps, warmup_steps=args.warmup_steps,
            base_lr=args.learning_rate,
        )
        for group in optimizer.param_groups:
            group["lr"] = scheduled_lr
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=True
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()

        step += 1
        if args.stage == "conversation":
            batch_index += 1
        lr = scheduled_lr

        record = {
            "stage": args.stage,
            "step": step,
            "loss": float(loss.detach().cpu()),
            "gradient_norm": float(torch.as_tensor(gradient_norm).detach().cpu()),
            "learning_rate": lr,
            "supervised_tokens": target_count,
            "device": str(device),
            "precision": precision_name,
        }
        if args.stage == "pretrain":
            # QZ1 Stage 0 is raw UTF-8 byte modeling: one byte is one token.
            # This is exposure count (sampling with replacement), not unique data.
            record.update({
                "training_byte_tokens_seen": step * args.batch_size * args.sequence_length,
                "pretraining_train_corpus_bytes": train_stream.length,
                "byte_tokens_seen_per_parameter": (
                    step * args.batch_size * args.sequence_length
                    / float(model.parameter_count(trainable_only=False))
                ),
            })
        if step % args.eval_every == 0 or step == args.steps:
            # Reuse one fixed held-out sample at every checkpoint so best-
            # checkpoint comparisons are not dominated by sample noise.
            validation_rng = random.Random(args.seed + 9_000_000)
            _sync_cpu_evaluator(model, cpu_evaluation_model)
            metrics = _validate(
                cpu_evaluation_model, args.stage, device=torch.device("cpu"),
                precision_dtype=None, chunk_size=args.chunk_size,
                eval_batches=args.eval_batches, train_dir=training_dir,
                tokenizer=tokenizer, validation_file=validation_file,
                rng=validation_rng, sequence_length=args.sequence_length,
            )
            record.update({
                "validation_loss": metrics["loss"],
                "validation_perplexity": metrics["perplexity"],
                "validation_tokens": metrics["tokens"],
            })
            if metrics["loss"] < best_validation_loss:
                best_validation_loss = metrics["loss"]
                best_payload = {
                    "format": "qz1-advanced-language-checkpoint-v1",
                    "stage": args.stage,
                    "architecture": model.ARCHITECTURE,
                    "model_manifest_sha256": binding["model_package_manifest_sha256"],
                    "model_parameter_count": model.parameter_count(trainable_only=False),
                    "dataset_fingerprint": dataset_fingerprint,
                    "tokenizer_fingerprint": tokenizer.fingerprint,
                    "optimizer": args.optimizer,
                    "precision": precision_name,
                    "step": step,
                    "epoch": epoch,
                    "initialized_from_stage": initialized_from_stage,
                    "batch_index": batch_index,
                    "best_validation_loss": best_validation_loss,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "python_rng": rng.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                }
                _atomic_torch_save(best_checkpoint_path, best_payload)

        print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            checkpoint_payload = {
                "format": "qz1-advanced-language-checkpoint-v1",
                "stage": args.stage,
                "architecture": model.ARCHITECTURE,
                "model_manifest_sha256": binding["model_package_manifest_sha256"],
                "model_parameter_count": model.parameter_count(trainable_only=False),
                "dataset_fingerprint": dataset_fingerprint,
                "tokenizer_fingerprint": tokenizer.fingerprint,
                "optimizer": args.optimizer,
                "precision": precision_name,
                "step": step,
                "epoch": epoch,
                "initialized_from_stage": initialized_from_stage,
                "batch_index": batch_index,
                "best_validation_loss": best_validation_loss,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "python_rng": rng.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            }
            digest = _atomic_torch_save(checkpoint_path, checkpoint_payload)
            _atomic_json(status_path, {
                "format": "qz1-advanced-language-status-v1",
                "stage": args.stage,
                "step": step,
                "epoch": epoch,
                "batch_index": batch_index,
                "status": "completed" if step == args.steps else "training_in_progress",
                "device": str(device),
                "precision": precision_name,
                "optimizer": args.optimizer,
                "checkpoint": checkpoint_path.relative_to(training_dir).as_posix(),
                "checkpoint_sha256": digest,
                "best_validation_loss": best_validation_loss,
                "best_checkpoint": best_checkpoint_path.relative_to(training_dir).as_posix()
                if best_checkpoint_path.is_file() else None,
                "best_checkpoint_sha256": sha256_file(best_checkpoint_path)
                if best_checkpoint_path.is_file() else None,
                "model_manifest_sha256": binding["model_package_manifest_sha256"],
                "dataset_fingerprint": dataset_fingerprint,
                # Keep the legacy field, but name the unit explicitly below.
                "training_tokens_seen": step * args.batch_size * args.sequence_length
                if args.stage == "pretrain" else None,
                "training_byte_tokens_seen": step * args.batch_size * args.sequence_length
                if args.stage == "pretrain" else None,
                "pretraining_train_corpus_bytes": train_stream.length
                if args.stage == "pretrain" else None,
                "pretraining_token_unit": "utf8_byte"
                if args.stage == "pretrain" else None,
                "byte_tokens_seen_per_parameter": (
                    step * args.batch_size * args.sequence_length
                    / float(model.parameter_count(trainable_only=False))
                ) if args.stage == "pretrain" else None,
            })
        if report_dir:
            # Keep a compact append-only metrics file; checkpoints are authoritative.
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    if train_stream is not None:
        train_stream.close()
    print(json.dumps({
        "status": "completed",
        "stage": args.stage,
        "global_step": step,
        "best_validation_loss": best_validation_loss,
        "device": str(device),
        "precision": precision_name,
        "optimizer": args.optimizer,
        "latest_checkpoint": str(checkpoint_path),
        "best_checkpoint": str(best_checkpoint_path) if best_checkpoint_path.is_file() else None,
        "dataset_fingerprint": dataset_fingerprint,
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
