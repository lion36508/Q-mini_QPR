# SPDX-License-Identifier: Apache-2.0
"""Trainable cognitive control heads and bounded latent-loop stopping."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .scratchpad import ALU_OPCODES, ALUInstruction, ALUOp, RegisterRef, opcode_arity


class CognitiveAction(IntEnum):
    THINK = 0
    CALL_ALU = 1
    EMIT = 2


@dataclass(frozen=True)
class CognitiveControlOutput:
    action_logits: Tensor
    uncertainty: Tensor
    residual: Tensor
    opcode_logits: Tensor
    src1_logits: Tensor
    src2_logits: Tensor
    dst_logits: Tensor


@dataclass(frozen=True)
class CognitiveDecision:
    action: CognitiveAction
    confidence: float
    uncertainty: float
    residual: float
    instruction: Optional[ALUInstruction] = None
    fallback_reason: Optional[str] = None


class QMiniLDLCognitiveController(nn.Module):
    """Small controller for THINK / CALL_ALU / EMIT and typed ALU operands.

    It predicts a command; it does not execute generated text or Python code.
    The exact ALU lives in the separate standard-library scratchpad module.
    """

    def __init__(self, model_dim: int, register_count: int = 32) -> None:
        super().__init__()
        for value, name in ((model_dim, "model_dim"), (register_count, "register_count")):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if register_count < 2:
            raise ValueError("register_count must be at least 2")
        self.model_dim = model_dim
        self.register_count = register_count
        self.opcodes = ALU_OPCODES

        self.action_head = nn.Linear(model_dim, len(CognitiveAction))
        self.uncertainty_head = nn.Linear(model_dim, 1)
        self.residual_head = nn.Linear(model_dim, 1)
        self.opcode_head = nn.Linear(model_dim, len(self.opcodes))
        self.src1_head = nn.Linear(model_dim, register_count)
        self.src2_head = nn.Linear(model_dim, register_count)
        self.dst_head = nn.Linear(model_dim, register_count)

    def forward(self, hidden_states: Tensor) -> CognitiveControlOutput:
        if not isinstance(hidden_states, Tensor):
            raise TypeError("hidden_states must be a torch.Tensor")
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.model_dim:
            raise ValueError(
                f"hidden_states must have shape [batch, time, {self.model_dim}]"
            )
        if not torch.is_floating_point(hidden_states):
            raise TypeError("hidden_states must be floating point")
        if hidden_states.device != self.action_head.weight.device:
            raise ValueError("hidden_states and controller parameters must share a device")

        return CognitiveControlOutput(
            action_logits=self.action_head(hidden_states),
            uncertainty=torch.sigmoid(self.uncertainty_head(hidden_states)).squeeze(-1),
            residual=F.softplus(self.residual_head(hidden_states)).squeeze(-1),
            opcode_logits=self.opcode_head(hidden_states),
            src1_logits=self.src1_head(hidden_states),
            src2_logits=self.src2_head(hidden_states),
            dst_logits=self.dst_head(hidden_states),
        )


def _select_vector(
    tensor: Tensor, batch_index: int, time_index: int, name: str
) -> Tensor:
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have shape [batch, time, classes]")
    batch, time, _ = tensor.shape
    if not -batch <= batch_index < batch:
        raise IndexError("batch_index is outside controller output")
    if not -time <= time_index < time:
        raise IndexError("time_index is outside controller output")
    return tensor[batch_index, time_index]


def _top_choice(logits: Tensor) -> tuple[int, float]:
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("controller logits contain NaN or Inf")
    probabilities = torch.softmax(logits.float(), dim=-1)
    confidence, index = probabilities.max(dim=-1)
    return int(index.item()), float(confidence.item())


def decode_control_decision(
    output: CognitiveControlOutput,
    *,
    batch_index: int = 0,
    time_index: int = -1,
    min_action_confidence: float = 0.50,
    min_instruction_confidence: float = 0.20,
) -> CognitiveDecision:
    """Decode one controller position into a typed, fail-closed decision."""
    for value, name in (
        (min_action_confidence, "min_action_confidence"),
        (min_instruction_confidence, "min_instruction_confidence"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"{name} must be finite and in [0, 1]")

    action_logits = _select_vector(
        output.action_logits, batch_index, time_index, "action_logits"
    )
    action_index, action_confidence = _top_choice(action_logits)
    uncertainty_tensor = output.uncertainty
    residual_tensor = output.residual
    if uncertainty_tensor.ndim != 2 or residual_tensor.ndim != 2:
        raise ValueError("uncertainty and residual must have shape [batch, time]")
    uncertainty = float(uncertainty_tensor[batch_index, time_index].detach().float().item())
    residual = float(residual_tensor[batch_index, time_index].detach().float().item())
    if not math.isfinite(uncertainty) or not 0.0 <= uncertainty <= 1.0:
        raise ValueError("controller uncertainty is invalid")
    if not math.isfinite(residual) or residual < 0.0:
        raise ValueError("controller residual is invalid")

    action = CognitiveAction(action_index)
    if action_confidence < min_action_confidence:
        return CognitiveDecision(
            CognitiveAction.THINK,
            action_confidence,
            uncertainty,
            residual,
            fallback_reason="action confidence below threshold",
        )
    if action is not CognitiveAction.CALL_ALU:
        return CognitiveDecision(action, action_confidence, uncertainty, residual)

    opcode_index, opcode_confidence = _top_choice(
        _select_vector(output.opcode_logits, batch_index, time_index, "opcode_logits")
    )
    src1_index, src1_confidence = _top_choice(
        _select_vector(output.src1_logits, batch_index, time_index, "src1_logits")
    )
    src2_index, src2_confidence = _top_choice(
        _select_vector(output.src2_logits, batch_index, time_index, "src2_logits")
    )
    dst_index, dst_confidence = _top_choice(
        _select_vector(output.dst_logits, batch_index, time_index, "dst_logits")
    )
    command_confidence = min(
        opcode_confidence, src1_confidence, dst_confidence,
        src2_confidence if opcode_arity(ALUOp(ALU_OPCODES[opcode_index])) == 2 else 1.0,
    )
    if command_confidence < min_instruction_confidence:
        return CognitiveDecision(
            CognitiveAction.THINK,
            action_confidence,
            uncertainty,
            residual,
            fallback_reason="ALU instruction confidence below threshold",
        )

    opcode = ALUOp(ALU_OPCODES[opcode_index])
    arity = opcode_arity(opcode)
    instruction = ALUInstruction(
        opcode=opcode,
        src1=RegisterRef(src1_index),
        src2=RegisterRef(src2_index) if arity == 2 else None,
        dst=RegisterRef(dst_index),
    )
    return CognitiveDecision(
        action,
        action_confidence,
        uncertainty,
        residual,
        instruction=instruction,
    )


@dataclass(frozen=True)
class HaltingDecision:
    halt: bool
    step: int
    stable_steps: int
    forced: bool


class EpistemicHaltController:
    """Two-step hysteresis with finite thresholds and a hard compute budget."""

    def __init__(
        self,
        *,
        uncertainty_threshold: float = 0.05,
        residual_threshold: float = 0.01,
        patience: int = 2,
        min_steps: int = 1,
        max_steps: int = 16,
    ) -> None:
        for value, name in (
            (patience, "patience"),
            (min_steps, "min_steps"),
            (max_steps, "max_steps"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if min_steps > max_steps:
            raise ValueError("min_steps cannot exceed max_steps")
        for value, name in (
            (uncertainty_threshold, "uncertainty_threshold"),
            (residual_threshold, "residual_threshold"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value < 0.0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if uncertainty_threshold > 1.0:
            raise ValueError("uncertainty_threshold must be at most 1")

        self.uncertainty_threshold = float(uncertainty_threshold)
        self.residual_threshold = float(residual_threshold)
        self.patience = patience
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.reset()

    def reset(self) -> None:
        self._steps = 0
        self._stable_steps = 0
        self._halted = False

    def state_dict(self) -> dict[str, object]:
        """Return policy thresholds and current hysteresis state."""
        return {
            "format": "qz1-epistemic-halt-v1",
            "uncertainty_threshold": self.uncertainty_threshold,
            "residual_threshold": self.residual_threshold,
            "patience": self.patience,
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "steps": self._steps,
            "stable_steps": self._stable_steps,
            "halted": self._halted,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore a compatible halting policy without changing its contract."""
        required = {
            "format", "uncertainty_threshold", "residual_threshold",
            "patience", "min_steps", "max_steps", "steps", "stable_steps", "halted",
        }
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("halting state has an invalid schema")
        if state["format"] != "qz1-epistemic-halt-v1":
            raise ValueError("unsupported halting state format")
        for name, current in (
            ("uncertainty_threshold", self.uncertainty_threshold),
            ("residual_threshold", self.residual_threshold),
            ("patience", self.patience),
            ("min_steps", self.min_steps),
            ("max_steps", self.max_steps),
        ):
            value = state[name]
            if isinstance(current, int):
                valid = not isinstance(value, bool) and isinstance(value, int) and value == current
            else:
                valid = (
                    not isinstance(value, bool) and isinstance(value, (int, float))
                    and math.isfinite(float(value)) and float(value) == current
                )
            if not valid:
                raise ValueError(f"halting {name} does not match this controller")
        steps, stable = state["steps"], state["stable_steps"]
        halted = state["halted"]
        if (
            isinstance(steps, bool) or not isinstance(steps, int)
            or isinstance(stable, bool) or not isinstance(stable, int)
            or not isinstance(halted, bool)
            or steps < 0 or steps > self.max_steps
            or stable < 0 or stable > steps
        ):
            raise ValueError("halting counters or flag are invalid")
        converged = steps >= self.min_steps and stable >= self.patience
        forced = steps >= self.max_steps and not converged
        if halted != (converged or forced):
            raise ValueError("halting flag is inconsistent with its counters")
        self._steps = steps
        self._stable_steps = stable
        self._halted = halted

    def observe(self, uncertainty: float, residual: float) -> HaltingDecision:
        if self._halted:
            raise RuntimeError("halting controller has already halted; call reset()")
        if (
            isinstance(uncertainty, bool)
            or not isinstance(uncertainty, (int, float))
            or not math.isfinite(float(uncertainty))
            or not 0.0 <= float(uncertainty) <= 1.0
        ):
            raise ValueError("uncertainty must be finite and in [0, 1]")
        if (
            isinstance(residual, bool)
            or not isinstance(residual, (int, float))
            or not math.isfinite(float(residual))
            or residual < 0.0
        ):
            raise ValueError("residual must be finite and non-negative")

        self._steps += 1
        stable = (
            uncertainty <= self.uncertainty_threshold
            and residual <= self.residual_threshold
        )
        self._stable_steps = self._stable_steps + 1 if stable else 0

        converged = (
            self._steps >= self.min_steps and self._stable_steps >= self.patience
        )
        forced = self._steps >= self.max_steps and not converged
        halt = converged or forced
        self._halted = halt
        return HaltingDecision(halt, self._steps, self._stable_steps, forced)
