# SPDX-License-Identifier: Apache-2.0
"""Anchored offline replay consolidation for the QZ1 40M language model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

import torch
from torch import Tensor

from qz1.brain_memory_40m import QZ1BrainMemory40M


@dataclass(frozen=True)
class SleepConsolidationReport:
    accepted: bool
    attempts: int
    replay_loss: float
    anchor_loss_before: float
    anchor_loss_after: float
    gradient_norm: float
    learning_rate: float
    replay_fingerprint: str
    anchor_fingerprint: str


def _model_fingerprint(model: QZ1BrainMemory40M) -> str:
    payload = {
        "architecture": model.__class__.__qualname__,
        "config": asdict(model.config),
        "parameters": [
            (name, tuple(parameter.shape), str(parameter.dtype))
            for name, parameter in model.named_parameters()
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validated_batches(batches: Sequence[Mapping[str, Tensor]], split: str):
    if not isinstance(batches, Sequence) or not batches:
        raise ValueError(f"{split} batches must be a non-empty sequence")
    normalized = []
    sample_hashes = set()
    for batch_index, batch in enumerate(batches):
        if not isinstance(batch, Mapping) or set(batch) != {
            "input_ids", "labels", "attention_mask"
        }:
            raise ValueError(f"{split}[{batch_index}] needs input_ids, labels and attention_mask")
        ids, labels, mask = batch["input_ids"], batch["labels"], batch["attention_mask"]
        if not all(isinstance(item, Tensor) and item.ndim == 2 for item in (ids, labels, mask)):
            raise ValueError(f"{split}[{batch_index}] tensors must be rank-2")
        if ids.shape != labels.shape or ids.shape != mask.shape:
            raise ValueError(f"{split}[{batch_index}] tensor shapes must match")
        if ids.shape[0] <= 0 or ids.shape[1] < 2:
            raise ValueError(f"{split}[{batch_index}] must contain non-empty sequences")
        if ids.dtype not in (torch.int32, torch.int64) or labels.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{split}[{batch_index}] IDs and labels must be integer tensors")
        if mask.dtype != torch.bool:
            raise TypeError(f"{split}[{batch_index}] attention_mask must be boolean")
        lengths = mask.sum(dim=1)
        expected_mask = torch.arange(ids.shape[1], device=mask.device).unsqueeze(0) < lengths.unsqueeze(1)
        if bool(mask.ne(expected_mask).any()):
            raise ValueError(f"{split}[{batch_index}] attention_mask must use contiguous right padding")
        if bool(((ids < 0) | (ids >= 272)).any()):
            raise ValueError(f"{split}[{batch_index}] contains an invalid input token")
        if bool((~mask & labels.ne(-100)).any()):
            raise ValueError(f"{split}[{batch_index}] padded labels must use ignore_index")
        if bool((mask[:, 1:] & labels[:, 1:].ne(-100)).sum() == 0):
            raise ValueError(f"{split}[{batch_index}] has no supervised next-token targets")
        for row in range(ids.shape[0]):
            length = int(lengths[row].item())
            prompt = ids[row, :length].detach().cpu().tolist()
            digest = hashlib.sha256(
                json.dumps(prompt, separators=(",", ":")).encode("ascii")
            ).hexdigest()
            if digest in sample_hashes:
                raise ValueError(f"{split} contains duplicate prompt/conversation rows")
            sample_hashes.add(digest)
        normalized.append({
            "input_ids": ids.detach().to(device="cpu", dtype=torch.long).clone(),
            "labels": labels.detach().to(device="cpu", dtype=torch.long).clone(),
            "attention_mask": mask.detach().to(device="cpu", dtype=torch.bool).clone(),
        })
    return normalized, sample_hashes


class QZ1SleepConsolidator:
    """Perform bounded wake-replay updates guarded by an immutable anchor set.

    The caller explicitly supplies disjoint replay and anchor batches. Fisher
    importance is accumulated from replay gradients; the exact same anchor
    prompts are evaluated before and after every attempt. Any failed gate or
    evaluator error restores all model parameters and Fisher state.
    """

    FORMAT = "qz1-language-sleep-state-v1"

    def __init__(
        self,
        model: QZ1BrainMemory40M,
        *,
        fisher_decay: float = 0.95,
        fisher_damping: float = 1.0e-3,
        max_grad_norm: float = 1.0,
    ) -> None:
        if not isinstance(model, QZ1BrainMemory40M):
            raise TypeError("model must be QZ1BrainMemory40M")
        for value, name in (
            (fisher_decay, "fisher_decay"),
            (fisher_damping, "fisher_damping"),
            (max_grad_norm, "max_grad_norm"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite numeric")
        if not 0.0 <= fisher_decay < 1.0 or fisher_damping < 0.0 or max_grad_norm <= 0.0:
            raise ValueError("Fisher decay must be in [0,1), damping non-negative and grad norm positive")
        self.model = model
        if any(parameter.device.type != "cpu" for parameter in model.parameters()):
            raise ValueError("QZ1 language sleep consolidation is CPU-only")
        self.fisher_decay = float(fisher_decay)
        self.fisher_damping = float(fisher_damping)
        self.max_grad_norm = float(max_grad_norm)
        self._model_fingerprint = _model_fingerprint(model)
        self._fisher = {
            name: torch.zeros_like(parameter, device="cpu")
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self._anchor_parameters = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    def _loss(self, batch: Mapping[str, Tensor], *, training: bool) -> tuple[Tensor, int]:
        ids = batch["input_ids"]
        labels = batch["labels"]
        mask = batch["attention_mask"]
        targets = int((
            mask[:, :-1] & mask[:, 1:] & labels[:, 1:].ne(-100)
        ).sum().item())
        if targets <= 0:
            raise ValueError("sleep batch has no supervised next-token targets")
        state = self.model.initial_memory_state(batch_size=ids.shape[0])
        run = self.model.forward_with_memory_state(
            ids,
            state,
            labels=labels,
            attention_mask=mask,
        )
        loss = run.output.loss
        if loss is None or loss.numel() != 1 or not bool(torch.isfinite(loss)):
            raise FloatingPointError("sleep loss must be one finite scalar")
        return loss.float(), targets

    def _evaluate(self, batches) -> float:
        was_training = self.model.training
        self.model.eval()
        weighted = 0.0
        targets = 0
        try:
            with torch.no_grad():
                for batch in batches:
                    loss, count = self._loss(batch, training=False)
                    weighted += float(loss.cpu()) * count
                    targets += count
        finally:
            self.model.train(was_training)
        if targets == 0:
            raise ValueError("anchor/replay evaluation contains no supervised targets")
        return weighted / targets

    def consolidate(
        self,
        replay_batches: Sequence[Mapping[str, Tensor]],
        anchor_batches: Sequence[Mapping[str, Tensor]],
        *,
        learning_rate: float = 1.0e-5,
        max_anchor_increase: float = 0.0,
        rollback_attempts: int = 3,
    ) -> SleepConsolidationReport:
        for value, name in (
            (learning_rate, "learning_rate"),
            (max_anchor_increase, "max_anchor_increase"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite numeric")
        if learning_rate <= 0 or max_anchor_increase < 0:
            raise ValueError("learning rate must be positive and anchor tolerance non-negative")
        if isinstance(rollback_attempts, bool) or not isinstance(rollback_attempts, int) or rollback_attempts < 1:
            raise ValueError("rollback_attempts must be a positive integer")

        replay, replay_ids = _validated_batches(replay_batches, "replay")
        anchors, anchor_ids = _validated_batches(anchor_batches, "anchor")
        overlap = replay_ids & anchor_ids
        if overlap:
            raise ValueError("wake/replay and immutable anchor conversations overlap")
        replay_digest = hashlib.sha256("".join(sorted(replay_ids)).encode("ascii")).hexdigest()
        anchor_digest = hashlib.sha256("".join(sorted(anchor_ids)).encode("ascii")).hexdigest()

        parameters = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            raise ValueError("sleep consolidation has no trainable parameters")
        original_parameters = {
            name: parameter.detach().clone()
            for name, parameter in parameters
        }
        original_fisher = {name: value.clone() for name, value in self._fisher.items()}
        original_anchor_parameters = {
            name: value.clone() for name, value in self._anchor_parameters.items()
        }

        was_training = self.model.training
        self.model.eval()
        try:
            anchor_before = self._evaluate(anchors)
            final_replay_loss = float("nan")
            final_grad_norm = float("nan")
            final_anchor_after = anchor_before
            for attempt in range(1, rollback_attempts + 1):
                with torch.no_grad():
                    for name, parameter in parameters:
                        parameter.copy_(original_parameters[name])
                self._fisher = {name: value.clone() for name, value in original_fisher.items()}
                self._anchor_parameters = {
                    name: value.clone() for name, value in original_anchor_parameters.items()
                }

                self.model.train()
                weighted_loss = None
                total_targets = 0
                for batch in replay:
                    loss, count = self._loss(batch, training=True)
                    weighted_loss = loss * count if weighted_loss is None else weighted_loss + loss * count
                    total_targets += count
                if weighted_loss is None or total_targets <= 0:
                    raise ValueError("replay set has no supervised tokens")
                replay_loss = weighted_loss / total_targets

                penalty = replay_loss.new_zeros(())
                for name, parameter in parameters:
                    fisher = self._fisher[name].to(parameter.device)
                    anchor_parameter = self._anchor_parameters[name].to(parameter.device)
                    penalty = penalty + (fisher * (parameter - anchor_parameter).square()).sum()
                objective = replay_loss + 0.5 * self.fisher_damping * penalty
                if not bool(torch.isfinite(objective)):
                    raise FloatingPointError("sleep objective is non-finite")
                gradients = torch.autograd.grad(
                    objective,
                    [parameter for _, parameter in parameters],
                    allow_unused=True,
                    retain_graph=False,
                    create_graph=False,
                )
                grad_tensors = []
                for (name, parameter), gradient in zip(parameters, gradients):
                    if gradient is None:
                        gradient = torch.zeros_like(parameter)
                    if not bool(torch.isfinite(gradient).all()):
                        raise FloatingPointError(f"sleep gradient for {name} is non-finite")
                    grad_tensors.append(gradient.detach())
                norm_sq = sum(float(torch.sum(gradient.float().square()).cpu()) for gradient in grad_tensors)
                grad_norm = math.sqrt(norm_sq)
                if not math.isfinite(grad_norm):
                    raise FloatingPointError("sleep gradient norm is non-finite")
                clip_scale = min(1.0, self.max_grad_norm / max(grad_norm, 1.0e-12))
                step_lr = float(learning_rate) * (0.5 ** (attempt - 1))
                with torch.no_grad():
                    for (_, parameter), gradient in zip(parameters, grad_tensors):
                        parameter.add_(gradient, alpha=-step_lr * clip_scale)

                self.model.eval()
                anchor_after = self._evaluate(anchors)
                final_replay_loss = float(replay_loss.detach().cpu())
                final_grad_norm = grad_norm
                final_anchor_after = anchor_after
                if (
                    math.isfinite(anchor_after)
                    and anchor_after <= anchor_before + float(max_anchor_increase)
                ):
                    with torch.no_grad():
                        for (name, _), gradient in zip(parameters, grad_tensors):
                            self._fisher[name] = (
                                self.fisher_decay * original_fisher[name]
                                + (1.0 - self.fisher_decay) * gradient.detach().cpu().square()
                            )
                        self._anchor_parameters = {
                            name: parameter.detach().cpu().clone()
                            for name, parameter in parameters
                        }
                    self.model.train(was_training)
                    return SleepConsolidationReport(
                        True, attempt, final_replay_loss, anchor_before,
                        anchor_after, final_grad_norm, step_lr,
                        replay_digest, anchor_digest,
                    )

            with torch.no_grad():
                for name, parameter in parameters:
                    parameter.copy_(original_parameters[name])
            self._fisher = original_fisher
            self._anchor_parameters = original_anchor_parameters
            self.model.train(was_training)
            return SleepConsolidationReport(
                False, rollback_attempts, final_replay_loss, anchor_before,
                final_anchor_after, final_grad_norm, 0.0,
                replay_digest, anchor_digest,
            )
        except BaseException:
            with torch.no_grad():
                for name, parameter in parameters:
                    parameter.copy_(original_parameters[name])
            self._fisher = original_fisher
            self._anchor_parameters = original_anchor_parameters
            self.model.train(was_training)
            raise

    def state_dict(self) -> dict[str, object]:
        return {
            "format": self.FORMAT,
            "model_fingerprint": self._model_fingerprint,
            "fisher_decay": self.fisher_decay,
            "fisher_damping": self.fisher_damping,
            "max_grad_norm": self.max_grad_norm,
            "fisher": {name: value.detach().cpu().clone() for name, value in self._fisher.items()},
            "anchor_parameters": {
                name: value.detach().cpu().clone()
                for name, value in self._anchor_parameters.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        required = {
            "format", "model_fingerprint", "fisher_decay", "fisher_damping",
            "max_grad_norm", "fisher", "anchor_parameters",
        }
        if not isinstance(state, Mapping) or set(state) != required:
            raise ValueError("sleep consolidation state has an invalid schema")
        if state["format"] != self.FORMAT or state["model_fingerprint"] != self._model_fingerprint:
            raise ValueError("sleep consolidation state belongs to a different model")
        for name, current in (
            ("fisher_decay", self.fisher_decay),
            ("fisher_damping", self.fisher_damping),
            ("max_grad_norm", self.max_grad_norm),
        ):
            value = state[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) != current:
                raise ValueError(f"sleep consolidation {name} mismatch")
        fisher = state["fisher"]
        anchors = state["anchor_parameters"]
        if not isinstance(fisher, Mapping) or not isinstance(anchors, Mapping):
            raise TypeError("sleep Fisher and anchor parameters must be mappings")
        if set(fisher) != set(self._fisher) or set(anchors) != set(self._anchor_parameters):
            raise ValueError("sleep state parameter names do not match model")
        next_fisher = {}
        next_anchors = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            fvalue, avalue = fisher[name], anchors[name]
            if not isinstance(fvalue, Tensor) or not isinstance(avalue, Tensor):
                raise TypeError(f"sleep state for {name} must be tensors")
            if fvalue.shape != parameter.shape or avalue.shape != parameter.shape:
                raise ValueError(f"sleep state shape mismatch for {name}")
            if not bool(torch.isfinite(fvalue).all()) or bool((fvalue < 0).any()):
                raise ValueError(f"Fisher state for {name} must be finite and non-negative")
            if not bool(torch.isfinite(avalue).all()):
                raise ValueError(f"anchor parameters for {name} must be finite")
            next_fisher[name] = fvalue.detach().cpu().clone()
            next_anchors[name] = avalue.detach().cpu().clone()
        self._fisher = next_fisher
        self._anchor_parameters = next_anchors


__all__ = [
    "QZ1SleepConsolidator",
    "SleepConsolidationReport",
]
