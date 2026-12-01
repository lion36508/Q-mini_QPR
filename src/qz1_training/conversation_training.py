# SPDX-License-Identifier: Apache-2.0
"""Chunked assistant-only language training for the 40M Brain+Memory model."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import tempfile
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qz1.brain_memory_40m import QZ1BrainMemory40M
from qz1.conversation_tokenizer import ByteConversationTokenizer, IGNORE_INDEX


@dataclass(frozen=True)
class ConversationTrainerConfig:
    chunk_size: int = 128
    learning_rate: float = 3.0e-4
    weight_decay: float = 1.0e-2
    max_grad_norm: float = 1.0
    warmup_steps: int = 100
    total_steps: int = 10_000
    min_learning_rate_ratio: float = 0.1

    def __post_init__(self) -> None:
        for value, name in (
            (self.chunk_size, "chunk_size"),
            (self.warmup_steps, "warmup_steps"),
            (self.total_steps, "total_steps"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.chunk_size <= 0 or self.total_steps <= 0 or self.warmup_steps < 0:
            raise ValueError("chunk_size/total_steps must be positive and warmup_steps non-negative")
        if self.warmup_steps >= self.total_steps and self.total_steps > 1:
            raise ValueError("warmup_steps must be smaller than total_steps")
        for value, name in (
            (self.learning_rate, "learning_rate"),
            (self.weight_decay, "weight_decay"),
            (self.max_grad_norm, "max_grad_norm"),
            (self.min_learning_rate_ratio, "min_learning_rate_ratio"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("learning rate/gradient norm must be positive and weight decay non-negative")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be in [0, 1]")


@dataclass(frozen=True)
class ConversationTrainStep:
    loss: float
    gradient_norm: float
    learning_rate: float
    supervised_tokens: int
    chunks: int
    step: int


@dataclass(frozen=True)
class ConversationValidationMetrics:
    loss: float
    perplexity: float
    supervised_tokens: int
    batches: int


def _validate_conversation_batch(
    input_ids: Tensor,
    labels: Tensor,
    attention_mask: Tensor,
    *,
    vocab_size: int,
    device: torch.device,
    split_name: str,
) -> None:
    """Validate token ranges and right-padding once before recurrent chunks.

    This function is deliberately called once per batch, before the hot
    chunk loop. It permits the trainer/generator to skip repeated accelerator
    min/max and mask reductions at each chunk while keeping the public
    recurrent model's default validation strict.
    """
    tensors = (input_ids, labels, attention_mask)
    if not all(isinstance(item, Tensor) and item.ndim == 2 for item in tensors):
        raise ValueError(f"{split_name} tensors must be rank-2")
    if input_ids.shape != labels.shape or input_ids.shape != attention_mask.shape:
        raise ValueError(f"{split_name} tensors must have identical [batch,time] shapes")
    batch, time = input_ids.shape
    if batch <= 0 or time < 2:
        raise ValueError(f"{split_name} batches need a non-empty batch and at least two tokens")
    if input_ids.dtype not in (torch.int32, torch.int64) or labels.dtype not in (
        torch.int32, torch.int64
    ):
        raise TypeError(f"{split_name} token IDs and labels must be integer tensors")
    if attention_mask.dtype != torch.bool:
        raise TypeError(f"{split_name} attention_mask must be boolean")
    if any(item.device != device for item in tensors):
        raise ValueError(f"{split_name} tensors must share the trainer/model device")

    lengths = attention_mask.sum(dim=1)
    expected_mask = (
        torch.arange(time, device=device).unsqueeze(0)
        < lengths.unsqueeze(1)
    )
    invalid_ids = ((input_ids < 0) | (input_ids >= vocab_size)).any()
    invalid_labels = (
        labels.ne(IGNORE_INDEX)
        & ((labels < 0) | (labels >= vocab_size))
    ).any()
    invalid_rows = lengths.le(0).any()
    invalid_padding = (
        (~attention_mask) & labels.ne(IGNORE_INDEX)
    ).any()
    invalid_mask_layout = attention_mask.ne(expected_mask).any()
    violations = torch.stack((
        invalid_ids,
        invalid_labels,
        invalid_rows,
        invalid_padding,
        invalid_mask_layout,
    )).any()
    if bool(violations.item()):
        # Additional scalar reads occur only on the error path to give a
        # precise diagnosis without imposing multiple barriers on valid data.
        if bool(invalid_ids.item()):
            raise ValueError(f"{split_name} input_ids contains an out-of-vocabulary token")
        if bool(invalid_labels.item()):
            raise ValueError(f"{split_name} labels contain an invalid token ID")
        if bool(invalid_rows.item()):
            raise ValueError(f"{split_name} contains an empty conversation row")
        if bool(invalid_padding.item()):
            raise ValueError(f"{split_name} padded positions must use ignore_index")
        raise ValueError(f"{split_name} attention_mask must be contiguous right-padding")


def _cpu_tree(value):
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    return value


def _config_fingerprint(model, trainer_config, tokenizer_fingerprint, dataset_fingerprint):
    payload = {
        "model_class": model.__class__.__qualname__,
        "model_config": asdict(model.config),
        "parameter_count": model.parameter_count(trainable_only=False),
        "trainer_config": asdict(trainer_config),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_initial_checkpoint(
    model: QZ1BrainMemory40M,
    path: str | os.PathLike[str],
    *,
    tokenizer_fingerprint: str,
) -> None:
    """Load only the CPU builder's step-zero checkpoint with exact config match."""
    if not isinstance(model, QZ1BrainMemory40M):
        raise TypeError("model must be QZ1BrainMemory40M")
    if not tokenizer_fingerprint:
        raise ValueError("tokenizer_fingerprint is required")
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "qz1-brain-memory-initial-weights-v1":
        raise ValueError("unsupported initial model checkpoint")
    if payload.get("architecture") != "QZ1-Brain-Memory-40M":
        raise ValueError("initial checkpoint architecture mismatch")
    if payload.get("tokenizer_fingerprint") != tokenizer_fingerprint:
        raise ValueError("initial checkpoint tokenizer fingerprint mismatch")
    if payload.get("parameter_count") != model.parameter_count(trainable_only=False):
        raise ValueError("initial checkpoint parameter count mismatch")
    if payload.get("model_config") != asdict(model.config):
        raise ValueError("initial checkpoint model configuration mismatch")
    if any(key in payload for key in ("optimizer_state", "scheduler_state", "dataset_fingerprint", "data_cursor")):
        raise ValueError("initial model artifact must not contain training state")
    model.load_state_dict(payload["model_state"], strict=True)


class QZ1ConversationTrainer:
    """Assistant-only next-token trainer with recurrent chunk carry and TBPTT.

    One batch row represents one conversation. Rows are padded by the supplied
    collator and masked by attention_mask. Recurrent memory is carried
    chronologically between chunks within a row, then detached at each
    chunk boundary. The final logit of a chunk predicts the first target token
    in the next chunk; this transition is counted exactly once.

    Stage 1 trains the language backbone and all of its recurrent memory
    projections. The separate cognitive controller and exact-number encoder
    remain frozen until they receive verified Stage-2 trace targets.
    """

    CHECKPOINT_FORMAT = "qz1-conversation-training-checkpoint-v1"

    def __init__(
        self,
        model: QZ1BrainMemory40M,
        *,
        tokenizer_fingerprint: str,
        dataset_fingerprint: str,
        config: Optional[ConversationTrainerConfig] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        if not isinstance(model, QZ1BrainMemory40M):
            raise TypeError("model must be QZ1BrainMemory40M")
        if not isinstance(tokenizer_fingerprint, str) or not tokenizer_fingerprint.strip():
            raise ValueError("tokenizer_fingerprint must be a non-empty string")
        if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint.strip():
            raise ValueError("dataset_fingerprint must be a non-empty string")
        if config is None:
            config = ConversationTrainerConfig()
        if not isinstance(config, ConversationTrainerConfig):
            raise TypeError("config must be ConversationTrainerConfig")

        self.model = model
        requested_device_type = (
            device.type if isinstance(device, torch.device)
            else str(device).split(":", 1)[0] if device is not None
            else None
        )
        if requested_device_type == "tpu":
            try:
                import torch_tpu  # noqa: F401 - registers the native PyTorch TPU backend
            except ImportError as exc:
                raise RuntimeError(
                    "device='tpu' requires the current torch_tpu package"
                ) from exc
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model.to(self.device)
        self.config = config
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.dataset_fingerprint = dataset_fingerprint

        for parameter in self.model.controller.parameters():
            parameter.requires_grad_(False)
        for parameter in self.model.number_encoder.parameters():
            parameter.requires_grad_(False)

        self.trainable_parameters = [
            parameter for parameter in self.model.core.parameters()
            if parameter.requires_grad
        ]
        if not self.trainable_parameters:
            raise ValueError("the language backbone has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            self.trainable_parameters,
            lr=float(config.learning_rate),
            weight_decay=float(config.weight_decay),
        )
        self.step_count = 0
        self.fingerprint = _config_fingerprint(
            self.model,
            self.config,
            self.tokenizer_fingerprint,
            self.dataset_fingerprint,
        )

    def learning_rate_for_step(self, step: int) -> float:
        """Warm up linearly, then cosine-decay to the configured LR floor."""
        if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
            raise ValueError("step must be a positive integer")
        total = self.config.total_steps
        warmup = self.config.warmup_steps
        base = float(self.config.learning_rate)
        floor = float(self.config.min_learning_rate_ratio)
        if total <= 1:
            return base
        if warmup > 0 and step <= warmup:
            return base * float(step) / float(warmup)
        decay_steps = max(1, total - warmup)
        progress = min(
            1.0,
            max(0.0, float(step - warmup) / float(decay_steps)),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base * (floor + (1.0 - floor) * cosine)

    def train_batch(
        self,
        batch: dict[str, Tensor],
    ) -> ConversationTrainStep:
        """Run one optimizer update, preserving memory between its chunks."""
        if not isinstance(batch, dict):
            raise TypeError("batch must be a mapping")
        if not {"input_ids", "labels", "attention_mask"}.issubset(batch):
            raise ValueError("batch requires input_ids, labels and attention_mask")
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        attention_mask = batch["attention_mask"]
        if not all(isinstance(item, Tensor) and item.ndim == 2 for item in (
            input_ids, labels, attention_mask
        )):
            raise ValueError("input_ids, labels and attention_mask must be rank-2 tensors")
        if input_ids.shape != labels.shape or input_ids.shape != attention_mask.shape:
            raise ValueError("all batch tensors must have the same shape")
        if input_ids.shape[0] <= 0 or input_ids.shape[1] < 2:
            raise ValueError("batch must contain at least one conversation and two tokens")
        if input_ids.dtype not in (torch.int32, torch.int64) or labels.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids and labels must use integer dtypes")
        if attention_mask.dtype != torch.bool:
            raise TypeError("attention_mask must be boolean")
        _validate_conversation_batch(
            input_ids,
            labels,
            attention_mask,
            vocab_size=self.model.config.vocab_size,
            device=self.device,
            split_name="training",
        )

        valid_targets = (
            attention_mask[:, :-1]
            & attention_mask[:, 1:]
            & labels[:, 1:].ne(IGNORE_INDEX)
        )
        total_targets = int(valid_targets.sum().item())
        if total_targets <= 0:
            raise ValueError("batch contains no assistant next-token targets")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        memory_state = self.model.initial_memory_state(batch_size=input_ids.shape[0])
        accumulated_loss = torch.zeros((), device=self.device, dtype=torch.float32)
        chunk_count = 0
        try:
            time = input_ids.shape[1]
            for start in range(0, time, self.config.chunk_size):
                end = min(time, start + self.config.chunk_size)
                chunk_ids = input_ids[:, start:end]
                chunk_mask = attention_mask[:, start:end]
                chunk_labels = labels[:, start:end]
                run = self.model.forward_with_memory_state(
                    chunk_ids,
                    memory_state,
                    attention_mask=chunk_mask,
                    validate_input_ids=False,
                    validate_attention_mask=False,
                )
                output = run.output
                logits = output.logits
                # Combine within-chunk and boundary targets before backward;
                # the recurrent graph must only be traversed once per chunk.
                chunk_loss_sum = None
                if end - start > 1:
                    within_logits = logits[:, :-1, :]
                    within_targets = chunk_labels[:, 1:]
                    within_valid = (
                        chunk_mask[:, :-1]
                        & chunk_mask[:, 1:]
                        & within_targets.ne(IGNORE_INDEX)
                    )
                    masked_targets = within_targets.masked_fill(
                        ~within_valid, IGNORE_INDEX
                    )
                    chunk_loss_sum = F.cross_entropy(
                        within_logits.reshape(-1, self.model.config.vocab_size),
                        masked_targets.reshape(-1).to(dtype=torch.long),
                        ignore_index=IGNORE_INDEX,
                        reduction="sum",
                    )

                # Include exactly one prediction across each chunk boundary.
                if end < time:
                    next_labels = labels[:, end]
                    next_mask = attention_mask[:, end]
                    boundary_valid = chunk_mask[:, -1] & next_mask & next_labels.ne(IGNORE_INDEX)
                    masked_boundary_targets = next_labels.masked_fill(
                        ~boundary_valid, IGNORE_INDEX
                    )
                    boundary_loss = F.cross_entropy(
                        logits[:, -1, :],
                        masked_boundary_targets.to(dtype=torch.long),
                        ignore_index=IGNORE_INDEX,
                        reduction="sum",
                    )
                    chunk_loss_sum = (
                        boundary_loss if chunk_loss_sum is None
                        else chunk_loss_sum + boundary_loss
                    )

                if chunk_loss_sum is not None:
                    (chunk_loss_sum / float(total_targets)).backward()
                    accumulated_loss = accumulated_loss + chunk_loss_sum.detach().float()

                # Fixed batch shapes are kept across chunks. Fully padded rows
                # are accepted by the Brain and their recurrent states are
                # frozen by the per-token attention mask. The state schema is
                # versioned and detached at each TBPTT boundary.
                memory_state = run.memory_state.detach()
                chunk_count += 1
            if not any(
                parameter.grad is not None
                for parameter in self.trainable_parameters
            ):
                raise RuntimeError("conversation loss produced no backbone gradients")
            # clip_grad_norm_ computes a single aggregate norm and rejects
            # non-finite gradients without synchronizing once per parameter.
            gradient_norm = nn.utils.clip_grad_norm_(
                self.trainable_parameters,
                max_norm=float(self.config.max_grad_norm),
                error_if_nonfinite=True,
            )
            # The schedule is derived from the optimizer step, so the
            # same config + checkpoint step resumes at the same learning rate.
            learning_rate = self.learning_rate_for_step(self.step_count + 1)
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
            # Native TorchTPU and CPU/CUDA use regular PyTorch optimizer semantics.
            self.optimizer.step()
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise

        self.step_count += 1
        return ConversationTrainStep(
            loss=float((accumulated_loss / float(total_targets)).cpu().item()),
            gradient_norm=float(gradient_norm.detach().float().cpu().item()),
            learning_rate=learning_rate,
            supervised_tokens=total_targets,
            chunks=chunk_count,
            step=self.step_count,
        )

    def save_checkpoint(
        self,
        path: str | os.PathLike[str],
        *,
        data_cursor: Optional[dict[str, int]] = None,
    ) -> str:
        """Atomically save model, optimizer and strict data/tokenizer identity."""
        if data_cursor is not None:
            if (
                not isinstance(data_cursor, dict)
                or set(data_cursor) != {"epoch", "batch_index"}
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    for value in data_cursor.values()
                )
            ):
                raise ValueError(
                    "data_cursor must contain non-negative integer epoch and batch_index fields"
                )
            json.dumps(data_cursor, sort_keys=True, allow_nan=False)
        destination = Path(path).expanduser()
        if destination.is_symlink():
            raise ValueError(f"training checkpoint target cannot be a symlink: {destination}")
        if destination.parent.is_symlink():
            raise ValueError(f"training checkpoint directory cannot be a symlink: {destination.parent}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": self.CHECKPOINT_FORMAT,
            "fingerprint": self.fingerprint,
            "model_config": asdict(self.model.config),
            "trainer_config": asdict(self.config),
            "parameter_count": self.model.parameter_count(trainable_only=False),
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "dataset_fingerprint": self.dataset_fingerprint,
            "data_cursor": data_cursor,
            "step": self.step_count,
            "model_state": _cpu_tree(self.model.state_dict()),
            "optimizer_state": _cpu_tree(self.optimizer.state_dict()),
            "torch_cpu_rng": torch.get_rng_state().cpu(),
            "python_rng": random.getstate(),
            "accelerator_rng": "backend RNG state is not captured; exact stochastic replay is not guaranteed",
        }
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, destination)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        digest = hashlib.sha256()
        with destination.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def load_checkpoint(
        self, path: str | os.PathLike[str]
    ) -> Optional[dict[str, int]]:
        """Restore a compatible trusted checkpoint and return its data cursor."""
        # Checkpoints contain only tensors and JSON-like primitive values;
        # never enable arbitrary pickle execution during resume.
        source = Path(path).expanduser()
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError(source)
        payload = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != self.CHECKPOINT_FORMAT:
            raise ValueError("unsupported conversation training checkpoint")
        if payload.get("fingerprint") != self.fingerprint:
            raise ValueError("model/trainer/tokenizer/dataset fingerprint mismatch")
        if payload.get("model_config") != asdict(self.model.config):
            raise ValueError("model configuration mismatch")
        if payload.get("parameter_count") != self.model.parameter_count(trainable_only=False):
            raise ValueError("model parameter count mismatch")
        step = payload.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("checkpoint step is invalid")
        data_cursor = payload.get("data_cursor")
        if data_cursor is not None and (
            not isinstance(data_cursor, dict)
            or set(data_cursor) != {"epoch", "batch_index"}
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
                for value in data_cursor.values()
            )
        ):
            raise ValueError("checkpoint data cursor is invalid")
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.step_count = step
        torch.set_rng_state(payload["torch_cpu_rng"].cpu())
        random.setstate(payload["python_rng"])
        return data_cursor


@torch.no_grad()
def evaluate_conversations(
    model: QZ1BrainMemory40M,
    batches,
    *,
    chunk_size: int = 128,
    device: Optional[torch.device | str] = None,
) -> ConversationValidationMetrics:
    """Evaluate masked assistant next-token loss without updating any weights.

    Validation uses a fresh recurrent state per conversation batch, carries
    memory between chronological chunks, and scores chunk-boundary targets
    exactly once. The caller must provide a held-out dataset with its own
    approved manifest entry and fingerprint.
    """
    if not isinstance(model, QZ1BrainMemory40M):
        raise TypeError("model must be QZ1BrainMemory40M")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    target_device = (
        torch.device(device) if device is not None
        else next(model.parameters()).device
    )
    model.to(target_device)
    was_training = model.training
    model.eval()
    total_loss = torch.zeros((), device=target_device, dtype=torch.float32)
    total_targets = 0
    batch_count = 0
    try:
        for raw_batch in batches:
            if not isinstance(raw_batch, dict) or not {
                "input_ids", "labels", "attention_mask"
            }.issubset(raw_batch):
                raise ValueError("each validation batch needs input_ids, labels and attention_mask")
            input_ids = raw_batch["input_ids"].to(target_device)
            labels = raw_batch["labels"].to(target_device)
            attention_mask = raw_batch["attention_mask"].to(target_device)
            _validate_conversation_batch(
                input_ids,
                labels,
                attention_mask,
                vocab_size=model.config.vocab_size,
                device=target_device,
                split_name="validation",
            )
            valid_targets = (
                attention_mask[:, :-1]
                & attention_mask[:, 1:]
                & labels[:, 1:].ne(IGNORE_INDEX)
            )
            batch_targets = int(valid_targets.sum().item())
            if batch_targets == 0:
                continue

            memory_state = model.initial_memory_state(batch_size=input_ids.shape[0])
            batch_loss = torch.zeros((), device=target_device, dtype=torch.float32)
            time = input_ids.shape[1]
            for start in range(0, time, chunk_size):
                end = min(time, start + chunk_size)
                run = model.forward_with_memory_state(
                    input_ids[:, start:end],
                    memory_state,
                    attention_mask=attention_mask[:, start:end],
                    validate_input_ids=False,
                    validate_attention_mask=False,
                )
                logits = run.output.logits
                chunk_loss = None
                if end - start > 1:
                    local_targets = labels[:, start + 1:end]
                    local_valid = (
                        attention_mask[:, start:end - 1]
                        & attention_mask[:, start + 1:end]
                        & local_targets.ne(IGNORE_INDEX)
                    )
                    masked_local_targets = local_targets.masked_fill(
                        ~local_valid, IGNORE_INDEX
                    )
                    chunk_loss = F.cross_entropy(
                        logits[:, :-1, :].reshape(-1, model.config.vocab_size),
                        masked_local_targets.reshape(-1).to(dtype=torch.long),
                        ignore_index=IGNORE_INDEX,
                        reduction="sum",
                    )
                if end < time:
                    boundary_targets = labels[:, end]
                    boundary_valid = (
                        attention_mask[:, end - 1]
                        & attention_mask[:, end]
                        & boundary_targets.ne(IGNORE_INDEX)
                    )
                    masked_boundary_targets = boundary_targets.masked_fill(
                        ~boundary_valid, IGNORE_INDEX
                    )
                    boundary_loss = F.cross_entropy(
                        logits[:, -1, :],
                        masked_boundary_targets.to(dtype=torch.long),
                        ignore_index=IGNORE_INDEX,
                        reduction="sum",
                    )
                    chunk_loss = (
                        boundary_loss if chunk_loss is None
                        else chunk_loss + boundary_loss
                    )
                if chunk_loss is not None:
                    batch_loss = batch_loss + chunk_loss.detach().float()
                memory_state = run.memory_state.detach()

            total_loss = total_loss + batch_loss
            total_targets += batch_targets
            batch_count += 1
    finally:
        model.train(was_training)

    if total_targets == 0:
        raise ValueError("validation split contains no supervised assistant tokens")
    mean_loss = float((total_loss / float(total_targets)).cpu().item())
    perplexity = math.exp(mean_loss) if mean_loss < 700.0 else float("inf")
    return ConversationValidationMetrics(
        loss=mean_loss,
        perplexity=perplexity,
        supervised_tokens=total_targets,
        batches=batch_count,
    )


__all__ = [
    "ConversationTrainStep",
    "ConversationTrainerConfig",
    "ConversationValidationMetrics",
    "QZ1ConversationTrainer",
    "evaluate_conversations",
    "load_initial_checkpoint",
]
