# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced Stage-2 cognitive/ALU training for QZ1 40M."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from qz1.brain_memory_40m import QZ1BrainMemory40M, QZ1BrainMemoryState
from qz1.cognitive import CognitiveAction
from qz1.scratchpad import ALU_OPCODES

from .alu_traces import IGNORE_INDEX, VerifiedCognitiveTrace


@dataclass(frozen=True)
class CognitiveTraceTrainMetrics:
    loss: float
    language_loss: float
    action_loss: float
    opcode_loss: float
    register_loss: float
    supervised_actions: int
    verified_alu_calls: int
    step: int


def _classification_loss(logits: Tensor, targets: Tensor, field: str) -> Tensor:
    if targets.shape != logits.shape[:2] or targets.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{field} targets must be integer [batch,time] tensors")
    if targets.device != logits.device:
        raise ValueError(f"{field} targets and logits must share a device")
    valid = targets.ne(IGNORE_INDEX)
    if bool(((targets[valid] < 0) | (targets[valid] >= logits.shape[-1])).any()):
        raise ValueError(f"{field} target contains an out-of-range class")
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.long().reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


class QZ1CognitiveTraceTrainer:
    """Train controller + exact-number feedback encoder from verified traces.

    The language backbone is frozen by default. Exact arithmetic runs outside
    autograd; verified results are injected into recurrent memory after the
    labelled CALL_ALU position, before the next token is processed.
    """

    def __init__(
        self,
        model: QZ1BrainMemory40M,
        *,
        learning_rate: float = 1.0e-4,
        max_grad_norm: float = 1.0,
        language_loss_weight: float = 0.1,
        train_backbone: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        if not isinstance(model, QZ1BrainMemory40M):
            raise TypeError("model must be QZ1BrainMemory40M")
        for value, name in (
            (learning_rate, "learning_rate"),
            (max_grad_norm, "max_grad_norm"),
            (language_loss_weight, "language_loss_weight"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite numeric")
        if learning_rate <= 0 or max_grad_norm <= 0 or language_loss_weight < 0:
            raise ValueError("learning rate and max_grad_norm must be positive; language loss weight non-negative")
        if not isinstance(train_backbone, bool):
            raise TypeError("train_backbone must be boolean")

        self.model = model
        self.device = torch.device(device)
        if self.device.type != "cpu":
            raise ValueError("Stage-2 reference trainer is CPU-only")
        self.model.to(self.device)
        self.train_backbone = train_backbone
        for parameter in self.model.core.parameters():
            parameter.requires_grad_(train_backbone)
        for parameter in self.model.controller.parameters():
            parameter.requires_grad_(True)
        for parameter in self.model.number_encoder.parameters():
            parameter.requires_grad_(True)

        self.parameters = [
            parameter for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if not self.parameters:
            raise ValueError("Stage-2 trainer has no trainable parameters")
        self.optimizer = torch.optim.AdamW(self.parameters, lr=float(learning_rate))
        self.max_grad_norm = float(max_grad_norm)
        self.language_loss_weight = float(language_loss_weight)
        self.step_count = 0

    def _forward_with_teacher_forced_results(
        self, trace: VerifiedCognitiveTrace
    ):
        token_ids = torch.tensor(
            trace.input_ids, dtype=torch.long, device=self.device
        ).unsqueeze(0)
        state = self.model.initial_memory_state(batch_size=1)
        output_segments = []
        start = 0
        for event in trace.alu_events:
            end = event.position + 1
            if end <= start:
                raise ValueError("verified ALU events are not in chronological order")
            run = self.model.forward_with_memory_state(
                token_ids[:, start:end], state,
            )
            output_segments.append(run.output)
            state = run.memory_state
            # Oracle-verified result is teacher-forced into every layer's fast
            # memory after the command token and before consuming the next token.
            _, injected_states = self.model.inject_exact_result(
                [event.result],
                initial_states=state.layer_states,
            )
            state = QZ1BrainMemoryState(
                format=self.model.MEMORY_STATE_FORMAT,
                batch_size=1,
                layer_states=tuple(injected_states),
                model_fingerprint=self.model.session_fingerprint,
            )
            start = end
        if start < token_ids.shape[1]:
            run = self.model.forward_with_memory_state(token_ids[:, start:], state)
            output_segments.append(run.output)
        if not output_segments:
            raise ValueError("trace produced no model output")
        return token_ids, output_segments

    def train_trace(self, trace: VerifiedCognitiveTrace) -> CognitiveTraceTrainMetrics:
        if not isinstance(trace, VerifiedCognitiveTrace):
            raise TypeError("trace must be a VerifiedCognitiveTrace from the verifier")
        if len(trace.input_ids) < 2:
            raise ValueError("trace needs at least two input tokens")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        token_ids, segments = self._forward_with_teacher_forced_results(trace)

        logits = torch.cat([segment.logits for segment in segments], dim=1)
        action_logits = torch.cat([segment.control.action_logits for segment in segments], dim=1)
        opcode_logits = torch.cat([segment.control.opcode_logits for segment in segments], dim=1)
        src1_logits = torch.cat([segment.control.src1_logits for segment in segments], dim=1)
        src2_logits = torch.cat([segment.control.src2_logits for segment in segments], dim=1)
        dst_logits = torch.cat([segment.control.dst_logits for segment in segments], dim=1)

        action = torch.tensor(trace.action_targets, device=self.device).unsqueeze(0)
        opcode = torch.tensor(trace.opcode_targets, device=self.device).unsqueeze(0)
        src1 = torch.tensor(trace.src1_targets, device=self.device).unsqueeze(0)
        src2 = torch.tensor(trace.src2_targets, device=self.device).unsqueeze(0)
        dst = torch.tensor(trace.dst_targets, device=self.device).unsqueeze(0)
        labels = torch.tensor(trace.language_labels, device=self.device).unsqueeze(0)

        action_loss = _classification_loss(action_logits, action, "action")
        opcode_loss = _classification_loss(opcode_logits, opcode, "opcode")
        src1_loss = _classification_loss(src1_logits, src1, "src1")
        src2_loss = _classification_loss(src2_logits, src2, "src2")
        dst_loss = _classification_loss(dst_logits, dst, "dst")
        register_loss = src1_loss + src2_loss + dst_loss

        shifted_targets = labels[:, 1:]
        if bool(shifted_targets.ne(IGNORE_INDEX).any()):
            language_loss = F.cross_entropy(
                logits[:, :-1, :].float().reshape(-1, self.model.config.vocab_size),
                shifted_targets.reshape(-1).long(),
                ignore_index=IGNORE_INDEX,
            )
        else:
            language_loss = logits.sum() * 0.0

        total = (
            action_loss + opcode_loss + register_loss
            + self.language_loss_weight * language_loss
        )
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("Stage-2 cognitive trace loss is non-finite")
        total.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.parameters, self.max_grad_norm, error_if_nonfinite=True
        )
        if not bool(torch.isfinite(gradient_norm)):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Stage-2 cognitive trace gradient is non-finite")
        self.optimizer.step()
        self.step_count += 1
        return CognitiveTraceTrainMetrics(
            loss=float(total.detach().cpu()),
            language_loss=float(language_loss.detach().cpu()),
            action_loss=float(action_loss.detach().cpu()),
            opcode_loss=float(opcode_loss.detach().cpu()),
            register_loss=float(register_loss.detach().cpu()),
            supervised_actions=sum(value != IGNORE_INDEX for value in trace.action_targets),
            verified_alu_calls=len(trace.alu_events),
            step=self.step_count,
        )


__all__ = [
    "CognitiveTraceTrainMetrics",
    "QZ1CognitiveTraceTrainer",
]
