# SPDX-License-Identifier: Apache-2.0
"""Minimal self-supervised trainer for the standalone non-verbal QZ1 brain."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from qmini.core.interface import SensoryPacket
from qmini.core.qz1_brain import QZ1CognitiveBrain


@dataclass(frozen=True)
class BrainTrainStep:
    """Scalar metrics for one completed optimizer update."""

    loss: float
    gradient_norm: float
    valid_transitions: int
    step: int


class BrainPredictiveTrainer:
    """Train the brain's predictive model from unlabeled sensory sequences.

    The trainer uses only the next-observation and next-vitals prediction
    objective. It does not require text, task labels, rewards, environment
    imports, or action demonstrations. Episode boundaries and caller-provided
    padding masks are excluded from the prediction loss.

    Each call is an independent training batch. Recurrent state is initialized
    by the brain for the batch; callers should mark episode starts in
    SensoryPacket.episode_reset. This avoids carrying hidden states computed
    with older parameter versions across optimizer updates.

    This trainer does not supervise the motor, executive-policy, or ALU
    decision heads. Their behavior requires interaction traces or another
    explicit objective and must not be inferred from predictive loss alone.
    """

    def __init__(
        self,
        brain: QZ1CognitiveBrain,
        *,
        learning_rate: float = 1.0e-3,
        weight_decay: float = 1.0e-2,
        max_grad_norm: float = 1.0,
    ) -> None:
        if not isinstance(brain, QZ1CognitiveBrain):
            raise TypeError("brain must be a QZ1CognitiveBrain")
        for value, name in (
            (learning_rate, "learning_rate"),
            (weight_decay, "weight_decay"),
            (max_grad_norm, "max_grad_norm"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")

        self.brain = brain
        self.max_grad_norm = float(max_grad_norm)
        parameters = [
            parameter for parameter in brain.parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            raise ValueError("brain has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
        self.step_count = 0

    def _transition_mask(
        self,
        packet: SensoryPacket,
        valid_mask: Tensor | None,
    ) -> Tensor:
        batch, time, _ = self.brain._validate_packet(packet)
        if valid_mask is None:
            valid = torch.ones(
                batch, time, dtype=torch.bool, device=packet.obs.device
            )
        else:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (batch, time):
                raise ValueError("valid_mask must have shape [B,T]")
            if valid_mask.dtype != torch.bool or valid_mask.device != packet.obs.device:
                raise TypeError("valid_mask must be boolean and share packet device")
            valid = valid_mask
        reset = packet.episode_reset
        if reset is None:
            reset = torch.zeros(
                batch, time, dtype=torch.bool, device=packet.obs.device
            )
        if time < 2:
            return torch.zeros(
                batch, 0, dtype=torch.bool, device=packet.obs.device
            )
        return valid[:, :-1] & valid[:, 1:] & (~reset[:, 1:])

    def train_step(
        self,
        packet: SensoryPacket,
        *,
        valid_mask: Tensor | None = None,
    ) -> BrainTrainStep:
        """Perform one AdamW update over valid within-episode transitions."""
        transitions = self._transition_mask(packet, valid_mask)
        valid_count = int(transitions.sum().item())
        if valid_count == 0:
            raise ValueError("training batch contains no valid next-state transitions")

        self.brain.train()
        self.optimizer.zero_grad(set_to_none=True)
        try:
            output = self.brain(packet)
            loss = self.brain.compute_sequence_self_supervised_loss(
                output, packet, valid_mask=valid_mask
            )
            if loss.numel() != 1 or not bool(torch.isfinite(loss).all()):
                raise FloatingPointError("predictive loss must be a finite scalar")
            loss.backward()

            parameters = [
                parameter for parameter in self.brain.parameters()
                if parameter.requires_grad
            ]
            gradients = [
                parameter.grad for parameter in parameters
                if parameter.grad is not None
            ]
            if not gradients:
                raise RuntimeError("predictive loss produced no parameter gradients")
            if not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
                raise FloatingPointError("predictive loss produced a non-finite gradient")

            gradient_norm = torch.nn.utils.clip_grad_norm_(
                parameters,
                max_norm=self.max_grad_norm,
                error_if_nonfinite=True,
            )
            self.optimizer.step()
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise

        self.step_count += 1
        return BrainTrainStep(
            loss=float(loss.detach().cpu().item()),
            gradient_norm=float(gradient_norm.detach().cpu().item()),
            valid_transitions=valid_count,
            step=self.step_count,
        )
