# SPDX-License-Identifier: Apache-2.0
"""Q-Mini-LDL v4 model composition: causal core plus cognitive control heads."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import Tensor, nn

from .cognitive import CognitiveControlOutput, QMiniLDLCognitiveController
from .cognitive_training import (
    CognitiveLossOutput,
    CognitiveTargets,
    compute_cognitive_loss,
)
from .language_model import QMiniLDLOutput, QMiniLDLForCausalLM
from .numeric import ExactNumber, ExactNumberEncoder
from .scratchpad import ALU_OPCODES


@dataclass(frozen=True)
class QMiniLDLV4Config:
    vocab_size: int
    model_dim: int
    num_layers: int
    num_heads: int
    key_dim: int
    value_dim: int
    ffn_multiplier: float = 2.0
    dropout: float = 0.0
    alpha_max: float = 0.999
    alpha_init: float = 0.95
    omega_max: float = 4.0
    register_count: int = 32
    numeric_max_digits: int = 128
    power_law_poles: int = 0
    tie_embeddings: bool = True
    debug_checks: bool = False

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "model_dim",
            "num_layers",
            "num_heads",
            "key_dim",
            "value_dim",
            "register_count",
            "numeric_max_digits",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if isinstance(self.power_law_poles, bool) or not isinstance(self.power_law_poles, int) or self.power_law_poles < 0:
            raise ValueError("power_law_poles must be a non-negative integer")
        if self.register_count < 2:
            raise ValueError("register_count must be at least 2")
        if isinstance(self.ffn_multiplier, bool) or not isinstance(
            self.ffn_multiplier, (int, float)
        ):
            raise TypeError("ffn_multiplier must be numeric")
        if not math.isfinite(float(self.ffn_multiplier)) or self.ffn_multiplier <= 0:
            raise ValueError("ffn_multiplier must be finite and positive")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise TypeError("dropout must be numeric")
        if not math.isfinite(float(self.dropout)) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be finite and in [0, 1)")
        if not 0.0 < self.alpha_init < self.alpha_max < 1.0:
            raise ValueError("require 0 < alpha_init < alpha_max < 1")
        if (
            isinstance(self.omega_max, bool)
            or not isinstance(self.omega_max, (int, float))
            or not math.isfinite(float(self.omega_max))
            or self.omega_max <= 0
        ):
            raise ValueError("omega_max must be finite and positive")
        if not isinstance(self.tie_embeddings, bool) or not isinstance(
            self.debug_checks, bool
        ):
            raise TypeError("tie_embeddings and debug_checks must be booleans")

    @classmethod
    def nano_10m(cls, *, vocab_size: int = 16_384) -> "QMiniLDLV4Config":
        """Reference Nano configuration; use the trained tokenizer's actual vocab size."""
        return cls(
            vocab_size=vocab_size,
            model_dim=256,
            num_layers=9,
            num_heads=4,
            key_dim=32,
            value_dim=32,
            ffn_multiplier=650 / 256,
            dropout=0.0,
            alpha_max=0.999,
            alpha_init=0.95,
            omega_max=4.0,
            register_count=32,
            tie_embeddings=True,
        )


@dataclass(frozen=True)
class QMiniLDLV4Output:
    logits: Tensor
    loss: Optional[Tensor]
    states: Optional[tuple[Tensor, ...]]
    control: CognitiveControlOutput
    hidden_states: Tensor
    power_law_states: Optional[tuple[Tensor, ...]]
    cognitive_loss: Optional[CognitiveLossOutput]
    joint_loss: Optional[Tensor]


class QMiniLDLV4(nn.Module):
    """Attention-free causal language model with native cognitive control.

    The neural network predicts typed THINK/CALL_ALU/EMIT actions. Exact
    arithmetic is performed by qz1.scratchpad.ExactScratchpad outside the
    differentiable graph; its results can be encoded into a subsequent
    context. No self-attention or GQA module is constructed.
    """

    def __init__(self, config: QMiniLDLV4Config) -> None:
        super().__init__()
        if not isinstance(config, QMiniLDLV4Config):
            raise TypeError("config must be a QMiniLDLV4Config")
        self.config = config
        self.core = QMiniLDLForCausalLM(
            vocab_size=config.vocab_size,
            model_dim=config.model_dim,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            key_dim=config.key_dim,
            value_dim=config.value_dim,
            ffn_multiplier=config.ffn_multiplier,
            dropout=config.dropout,
            alpha_max=config.alpha_max,
            alpha_init=config.alpha_init,
            omega_max=config.omega_max,
            tie_embeddings=config.tie_embeddings,
            debug_checks=config.debug_checks,
            power_law_poles=config.power_law_poles,
        )
        self.controller = QMiniLDLCognitiveController(
            model_dim=config.model_dim,
            register_count=config.register_count,
        )
        self.number_encoder = ExactNumberEncoder(
            model_dim=config.model_dim,
            max_digits=config.numeric_max_digits,
        )


    def inject_exact_result(
        self,
        values: Sequence[ExactNumber],
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_power_law_states: Optional[Sequence[Optional[Tensor]]] = None,
    ):
        """Encode exact ALU values and write them into every layer's fast memory.

        The scratchpad retains exact int/Fraction values. This method creates a
        learned digit-structured embedding and injects it using beta=1 writes.
        """
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise TypeError("values must be a sequence of exact int/Fraction values")
        features = self.number_encoder(values)
        return self.core.inject_exact_feature(
            features,
            initial_states=initial_states,
            initial_power_law_states=initial_power_law_states,
        )


    def parameter_count(self, *, trainable_only: bool = True) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if (parameter.requires_grad or not trainable_only)
        )

    @property
    def opcode_count(self) -> int:
        return len(ALU_OPCODES)

    def forward(
        self,
        input_ids: Tensor,
        labels: Optional[Tensor] = None,
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_power_law_states: Optional[Sequence[Optional[Tensor]]] = None,
        return_states: bool = False,
        cognitive_targets: Optional[CognitiveTargets] = None,
        attention_mask: Optional[Tensor] = None,
        input_context: Optional[Tensor] = None,
        episode_reset: Optional[Tensor] = None,
        validate_input_ids: bool = True,
        validate_attention_mask: bool = True,
    ) -> QMiniLDLV4Output:
        core_output: QMiniLDLOutput = self.core(
            input_ids,
            labels=labels,
            initial_states=initial_states,
            initial_power_law_states=initial_power_law_states,
            return_states=return_states,
            return_hidden=True,
            attention_mask=attention_mask,
            input_context=input_context,
            episode_reset=episode_reset,
            validate_input_ids=validate_input_ids,
            validate_attention_mask=validate_attention_mask,
        )
        if core_output.hidden_states is None:
            raise RuntimeError("causal core did not return hidden states")
        control = self.controller(core_output.hidden_states)
        control_loss = (
            compute_cognitive_loss(control, cognitive_targets, token_mask=attention_mask)
            if cognitive_targets is not None else None
        )
        if core_output.loss is None:
            joint_loss = control_loss.total if control_loss is not None else None
        elif control_loss is None:
            joint_loss = core_output.loss
        else:
            joint_loss = core_output.loss + control_loss.total

        return QMiniLDLV4Output(
            logits=core_output.logits,
            loss=core_output.loss,
            states=core_output.states,
            control=control,
            hidden_states=core_output.hidden_states,
            power_law_states=core_output.power_law_states,
            cognitive_loss=control_loss,
            joint_loss=joint_loss,
        )
