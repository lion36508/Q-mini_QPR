# SPDX-License-Identifier: Apache-2.0
"""Resumable PyTorch trainer for Q-Mini-LDL v4.

There is no implicit training-step cap. The iterable may be finite, or callers
may provide max_steps as an explicit per-invocation budget.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Callable, Iterable, Mapping, Optional

import torch
from torch import Tensor, nn

from .cognitive_training import CognitiveTargets


@dataclass(frozen=True)
class TrainerConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    gradient_accumulation_steps: int = 1
    grad_clip_norm: float = 1.0
    warmup_steps: int = 0
    scheduler: str = "constant"
    total_steps: Optional[int] = None
    precision: str = "fp32"
    require_cognitive_targets: bool = True

    def __post_init__(self) -> None:
        for value, name in (
            (self.learning_rate, "learning_rate"),
            (self.weight_decay, "weight_decay"),
            (self.eps, "eps"),
            (self.grad_clip_norm, "grad_clip_norm"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be finite and numeric")
        if self.learning_rate <= 0 or self.eps <= 0 or self.grad_clip_norm <= 0:
            raise ValueError("learning_rate, eps, and grad_clip_norm must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if (
            not isinstance(self.betas, tuple)
            or len(self.betas) != 2
            or any(
                isinstance(beta, bool)
                or not isinstance(beta, (int, float))
                or not math.isfinite(float(beta))
                or not 0.0 <= beta < 1.0
                for beta in self.betas
            )
        ):
            raise ValueError("betas must be a pair of finite values in [0, 1)")
        for value, name in (
            (self.gradient_accumulation_steps, "gradient_accumulation_steps"),
            (self.warmup_steps, "warmup_steps"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1")
        if self.scheduler not in ("constant", "cosine"):
            raise ValueError("scheduler must be 'constant' or 'cosine'")
        if self.total_steps is not None:
            if (
                isinstance(self.total_steps, bool)
                or not isinstance(self.total_steps, int)
                or self.total_steps <= 0
            ):
                raise ValueError("total_steps must be a positive integer or None")
        if self.scheduler == "cosine":
            if self.total_steps is None or self.total_steps <= self.warmup_steps:
                raise ValueError("cosine scheduler requires total_steps > warmup_steps")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16, or bf16")
        if not isinstance(self.require_cognitive_targets, bool):
            raise TypeError("require_cognitive_targets must be boolean")


@dataclass(frozen=True)
class TrainingMetrics:
    global_step: int
    loss: float
    language_loss: Optional[float]
    cognitive_loss: Optional[float]
    gradient_norm: float
    learning_rate: float


@dataclass(frozen=True)
class TrainingSummary:
    initial_step: int
    final_step: int
    batches_processed: int
    tokens_processed: int
    last_metrics: Optional[TrainingMetrics]


def _stable_fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class QMiniLDLTrainer:
    """AdamW trainer with accumulation and atomic, compatibility-checked resume."""

    CHECKPOINT_SCHEMA_VERSION = 1

    def __init__(
        self,
        model: nn.Module,
        config: TrainerConfig,
        *,
        tokenizer_fingerprint: str,
        dataset_fingerprint: str,
        device: Optional[torch.device] = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not isinstance(config, TrainerConfig):
            raise TypeError("config must be a TrainerConfig")
        for value, name in (
            (tokenizer_fingerprint, "tokenizer_fingerprint"),
            (dataset_fingerprint, "dataset_fingerprint"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty stable string")
        if not hasattr(model, "config") or not is_dataclass(model.config):
            raise TypeError("model must expose a dataclass config for strict checkpointing")

        self.model = model
        self.config = config
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model.to(self.device)
        if config.precision != "fp32" and self.device.type != "cuda":
            raise ValueError("fp16/bf16 autocast is currently supported only on CUDA")

        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.dataset_fingerprint = dataset_fingerprint
        self.model_config = asdict(model.config)
        self.config_fingerprint = _stable_fingerprint({
            "model_class": model.__class__.__qualname__,
            "model_config": self.model_config,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "trainer_config": asdict(config),
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "dataset_fingerprint": dataset_fingerprint,
        })

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(config.learning_rate),
            betas=tuple(float(value) for value in config.betas),
            eps=float(config.eps),
            weight_decay=float(config.weight_decay),
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=self._lr_multiplier
        )
        scaler_enabled = config.precision == "fp16" and self.device.type == "cuda"
        try:
            # Canonical API on current PyTorch releases.
            self.scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
        except (AttributeError, TypeError):
            # Keep the declared torch>=2.2 compatibility floor.
            self.scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

        self.global_step = 0
        self.micro_step = 0
        self.batches_seen = 0
        self.tokens_seen = 0
        self._pending_micro_batches = 0
        self.optimizer.zero_grad(set_to_none=True)

    def _lr_multiplier(self, step: int) -> float:
        if self.config.warmup_steps > 0 and step < self.config.warmup_steps:
            return float(step + 1) / float(self.config.warmup_steps)
        if self.config.scheduler == "constant":
            return 1.0
        total = int(self.config.total_steps)
        denominator = max(1, total - self.config.warmup_steps)
        progress = min(1.0, max(0.0, (step - self.config.warmup_steps) / denominator))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _autocast_context(self):
        if self.device.type != "cuda" or self.config.precision == "fp32":
            from contextlib import nullcontext
            return nullcontext()
        dtype = torch.float16 if self.config.precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)

    def _optimizer_step(self, gradient_rescale: float = 1.0) -> float:
        is_xla = self.device.type == "xla"
        if not is_xla:
            self.scaler.unscale_(self.optimizer)
        if gradient_rescale != 1.0:
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(gradient_rescale)

        norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=float(self.config.grad_clip_norm)
        )
        norm_value = float(norm.detach().float().item())
        if not math.isfinite(norm_value):
            self.optimizer.zero_grad(set_to_none=True)
            self._pending_micro_batches = 0
            raise FloatingPointError("non-finite gradient norm; optimizer step aborted")

        if is_xla:
            # XLA is lazy: optimizer_step performs the update and device
            # barrier. The trainer intentionally admits FP32 only on XLA
            # until its autocast path has been exercised on real TPU hardware.
            try:
                import torch_xla.core.xla_model as xm
            except ImportError as exc:
                raise RuntimeError(
                    "device='xla' requires the torch_xla runtime"
                ) from exc
            xm.optimizer_step(self.optimizer, barrier=True)
            optimizer_updated = True
        else:
            previous_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            current_scale = self.scaler.get_scale()
            optimizer_updated = (
                not self.scaler.is_enabled() or current_scale >= previous_scale
            )
        if optimizer_updated:
            self.scheduler.step()
            self.global_step += 1

        self.optimizer.zero_grad(set_to_none=True)
        self._pending_micro_batches = 0
        return norm_value

    def train(
        self,
        batches: Iterable[Mapping[str, Any]],
        *,
        max_steps: Optional[int] = None,
        on_step: Optional[Callable[[TrainingMetrics], None]] = None,
    ) -> TrainingSummary:
        """Train with exact per-objective denominators inside each accumulation window.

        A window is prefetched up to gradient_accumulation_steps batches. Each
        objective is normalized by its own total supervised support across that
        window before gradients are accumulated. This keeps LM, action, opcode,
        register, calibration, and CGCM energy objectives independent when their
        masks have different densities.
        """
        from itertools import islice

        if max_steps is not None and (
            isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0
        ):
            raise ValueError("max_steps must be a positive integer or None")
        if on_step is not None and not callable(on_step):
            raise TypeError("on_step must be callable")
        if self._pending_micro_batches:
            raise RuntimeError("cannot start a training pass with pending gradients")

        initial_step = self.global_step
        processed_before = self.batches_seen
        tokens_before = self.tokens_seen
        accumulation = self.config.gradient_accumulation_steps
        target_step = None if max_steps is None else initial_step + max_steps
        iterator = iter(batches)
        last_metrics: Optional[TrainingMetrics] = None

        # These coefficients match compute_cognitive_loss's public defaults.
        cognitive_coefficients = {
            "action": 1.0,
            "opcode": 1.0,
            "src1": 1.0,
            "src2": 1.0,
            "dst": 1.0,
            "uncertainty": 0.1,
            "residual": 0.1,
        }
        energy_weight = float(getattr(getattr(self.model, "config", None),
                                      "cognitive_energy_weight", 0.0))

        def inspect_batch(batch: Mapping[str, Any]) -> dict[str, int]:
            if not isinstance(batch, Mapping):
                raise TypeError("each batch must be a mapping")
            input_ids = batch.get("input_ids")
            if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
                raise TypeError("each batch must contain a rank-2 tensor input_ids")
            if input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
                raise ValueError("input_ids must have non-empty batch and time dimensions")

            raw_mask = batch.get("attention_mask")
            if raw_mask is None:
                mask = torch.ones(input_ids.shape, dtype=torch.bool, device="cpu")
            else:
                if not isinstance(raw_mask, Tensor) or tuple(raw_mask.shape) != tuple(input_ids.shape):
                    raise ValueError("attention_mask must have the same [batch, time] shape as input_ids")
                if raw_mask.dtype != torch.bool:
                    raise TypeError("attention_mask must be boolean")
                mask = raw_mask.detach().to(device="cpu")
            if not bool(mask.any(dim=1).all()):
                raise ValueError("every training example must contain at least one valid token")

            labels = batch.get("labels", input_ids)
            if labels is not None:
                if not isinstance(labels, Tensor) or tuple(labels.shape) != tuple(input_ids.shape):
                    raise ValueError("labels must be a tensor with the same [batch, time] shape as input_ids")
                labels_cpu = labels.detach().to(device="cpu")
                lm_count = 0
                if labels.shape[1] > 1:
                    transitions = mask[:, :-1] & mask[:, 1:]
                    lm_count = int(((labels_cpu[:, 1:] != -100) & transitions).sum().item())
            else:
                lm_count = 0

            counts = {
                "inputs": int(mask.sum().item()),
                "lm": lm_count,
                "action": 0,
                "opcode": 0,
                "src1": 0,
                "src2": 0,
                "dst": 0,
                "uncertainty": 0,
                "residual": 0,
                "energy": int(mask.sum().item()),
            }
            cognitive_targets = batch.get("cognitive_targets")
            if self.config.require_cognitive_targets and cognitive_targets is None:
                raise ValueError(
                    "cognitive_targets are required; controller heads must not be silently left untrained"
                )
            if cognitive_targets is not None:
                if not isinstance(cognitive_targets, CognitiveTargets):
                    raise TypeError("cognitive_targets must be a CognitiveTargets instance")
                for name in ("actions", "opcodes", "src1", "src2", "dst"):
                    target = getattr(cognitive_targets, name)
                    if target is None:
                        continue
                    if not isinstance(target, Tensor) or tuple(target.shape) != tuple(input_ids.shape):
                        raise ValueError(f"cognitive target {name} must match input_ids shape")
                    counts[name] = int(
                        ((target.detach().to(device="cpu") != -100) & mask).sum().item()
                    )
                for name, mask_name in (
                    ("uncertainty", "uncertainty_mask"),
                    ("residual", "residual_mask"),
                ):
                    target = getattr(cognitive_targets, name)
                    if target is None:
                        continue
                    target_mask = getattr(cognitive_targets, mask_name)
                    if target_mask is None:
                        valid = mask
                    else:
                        if (
                            not isinstance(target_mask, Tensor)
                            or tuple(target_mask.shape) != tuple(input_ids.shape)
                            or target_mask.dtype != torch.bool
                        ):
                            raise ValueError(f"{mask_name} must be a boolean tensor matching input_ids")
                        valid = target_mask.detach().to(device="cpu") & mask
                    counts[name] = int(valid.sum().item())
            return counts

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        while target_step is None or self.global_step < target_step:
            # Pull no more than one accumulation window: this preserves exact
            # data cursors for streaming iterators when max_steps is specified.
            raw_group = list(islice(iterator, accumulation))
            if not raw_group:
                break
            group_counts = [inspect_batch(batch) for batch in raw_group]
            denominators = {
                name: sum(counts[name] for counts in group_counts)
                for name in (
                    "lm", "action", "opcode", "src1", "src2", "dst",
                    "uncertainty", "residual", "energy",
                )
            }

            group_total = 0.0
            group_language = 0.0
            group_cognitive = 0.0
            group_batches = 0
            group_tokens = 0
            self.optimizer.zero_grad(set_to_none=True)

            for batch, counts in zip(raw_group, group_counts):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
                else:
                    attention_mask = attention_mask.to(self.device)
                labels = batch.get("labels", batch["input_ids"])
                if labels is not None:
                    labels = labels.to(self.device)

                cognitive_targets = batch.get("cognitive_targets")
                if cognitive_targets is not None:
                    cognitive_targets = CognitiveTargets(
                        actions=cognitive_targets.actions.to(self.device),
                        opcodes=cognitive_targets.opcodes.to(self.device) if cognitive_targets.opcodes is not None else None,
                        src1=cognitive_targets.src1.to(self.device) if cognitive_targets.src1 is not None else None,
                        src2=cognitive_targets.src2.to(self.device) if cognitive_targets.src2 is not None else None,
                        dst=cognitive_targets.dst.to(self.device) if cognitive_targets.dst is not None else None,
                        uncertainty=cognitive_targets.uncertainty.to(self.device) if cognitive_targets.uncertainty is not None else None,
                        residual=cognitive_targets.residual.to(self.device) if cognitive_targets.residual is not None else None,
                        uncertainty_mask=cognitive_targets.uncertainty_mask.to(self.device) if cognitive_targets.uncertainty_mask is not None else None,
                        residual_mask=cognitive_targets.residual_mask.to(self.device) if cognitive_targets.residual_mask is not None else None,
                    )

                with self._autocast_context():
                    output = self.model(
                        input_ids,
                        labels=labels,
                        cognitive_targets=cognitive_targets,
                        attention_mask=attention_mask,
                    )

                objective_loss: Optional[Tensor] = None
                batch_language = 0.0
                batch_cognitive = 0.0

                if output.loss is not None and denominators["lm"] > 0 and counts["lm"] > 0:
                    language_term = output.loss * (
                        float(counts["lm"]) / float(denominators["lm"])
                    )
                    objective_loss = language_term if objective_loss is None else objective_loss + language_term
                    batch_language = float(language_term.detach().float().item())

                cognitive_output = getattr(output, "cognitive_loss", None)
                if cognitive_output is not None:
                    for name, coefficient in cognitive_coefficients.items():
                        count = counts[name]
                        denominator = denominators[name]
                        if count == 0 or denominator == 0:
                            continue
                        component = getattr(cognitive_output, name)
                        term = component * (
                            coefficient * float(count) / float(denominator)
                        )
                        objective_loss = term if objective_loss is None else objective_loss + term
                        batch_cognitive += float(term.detach().float().item())

                cognitive_energy = getattr(output, "cognitive_energy", None)
                if cognitive_energy is not None and energy_weight > 0.0 and denominators["energy"] > 0:
                    energy_values = cognitive_energy.total
                    if tuple(energy_values.shape) != tuple(attention_mask.shape):
                        raise ValueError("cognitive energy must have shape [batch, time]")
                    energy_term = (
                        energy_values * attention_mask.to(dtype=energy_values.dtype)
                    ).sum() * (energy_weight / float(denominators["energy"]))
                    objective_loss = energy_term if objective_loss is None else objective_loss + energy_term
                    batch_cognitive += float(energy_term.detach().float().item())

                if objective_loss is None:
                    raise ValueError(
                        "batch group produced no supervised objective; provide labels and/or cognitive targets"
                    )
                if not bool(torch.isfinite(objective_loss.detach()).all()):
                    raise FloatingPointError("non-finite training loss; optimizer update aborted")

                self.scaler.scale(objective_loss).backward()
                self._pending_micro_batches += 1
                group_total += float(objective_loss.detach().float().item())
                group_language += batch_language
                group_cognitive += batch_cognitive
                group_batches += 1
                group_tokens += counts["inputs"]
                self.micro_step += 1
                self.batches_seen += 1
                self.tokens_seen += counts["inputs"]

            gradient_norm = self._optimizer_step()
            last_metrics = TrainingMetrics(
                global_step=self.global_step,
                loss=group_total,
                language_loss=group_language if denominators["lm"] > 0 else None,
                cognitive_loss=group_cognitive if any(
                    denominators[name] > 0 for name in (
                        "action", "opcode", "src1", "src2", "dst",
                        "uncertainty", "residual", "energy",
                    )
                ) else None,
                gradient_norm=gradient_norm,
                learning_rate=float(self.optimizer.param_groups[0]["lr"]),
            )
            if on_step is not None and self.global_step > initial_step:
                on_step(last_metrics)

        return TrainingSummary(
            initial_step=initial_step,
            final_step=self.global_step,
            batches_processed=self.batches_seen - processed_before,
            tokens_processed=self.tokens_seen - tokens_before,
            last_metrics=last_metrics,
        )

    def _checkpoint_payload(self, data_cursor: Any) -> dict[str, Any]:
        if self._pending_micro_batches:
            raise RuntimeError("checkpoints are only allowed at optimizer-step boundaries")
        # The data cursor must be JSON-safe so it can be inspected and reproduced.
        json.dumps(data_cursor, sort_keys=True, allow_nan=False)
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        return {
            "metadata": {
                "schema_version": self.CHECKPOINT_SCHEMA_VERSION,
                "config_fingerprint": self.config_fingerprint,
                "model_class": self.model.__class__.__qualname__,
                "model_config": self.model_config,
                "trainer_config": asdict(self.config),
                "tokenizer_fingerprint": self.tokenizer_fingerprint,
                "dataset_fingerprint": self.dataset_fingerprint,
                "data_cursor": data_cursor,
            },
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "progress": {
                "global_step": self.global_step,
                "micro_step": self.micro_step,
                "batches_seen": self.batches_seen,
                "tokens_seen": self.tokens_seen,
            },
            "rng": {
                "python": random.getstate(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": cuda_rng,
            },
        }

    def save_checkpoint(self, path: os.PathLike[str] | str, *, data_cursor: Any = None) -> str:
        """Atomically save a trusted local checkpoint and return its SHA-256."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self._checkpoint_payload(data_cursor)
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

    def load_checkpoint(self, path: os.PathLike[str] | str) -> Any:
        """Strictly restore model/optimizer/scheduler/scaler and RNG state.

        Only load checkpoint files created by a trusted Q-Mini-LDL training run:
        PyTorch checkpoint deserialization uses Python pickle internally.
        """
        if self._pending_micro_batches:
            raise RuntimeError("cannot restore while gradients are pending")
        payload = torch.load(path, map_location=self.device, weights_only=False)
        metadata = payload.get("metadata", {})
        if metadata.get("schema_version") != self.CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("unsupported checkpoint schema version")
        if metadata.get("config_fingerprint") != self.config_fingerprint:
            raise ValueError(
                "checkpoint/model/trainer/tokenizer/dataset fingerprint mismatch"
            )

        self.model.load_state_dict(payload["model"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.scaler.load_state_dict(payload.get("scaler", {}))
        progress = payload["progress"]
        self.global_step = int(progress["global_step"])
        self.micro_step = int(progress["micro_step"])
        self.batches_seen = int(progress["batches_seen"])
        self.tokens_seen = int(progress["tokens_seen"])

        rng = payload["rng"]
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch_cpu"].cpu())
        if rng.get("torch_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["torch_cuda"])
        return metadata.get("data_cursor")
