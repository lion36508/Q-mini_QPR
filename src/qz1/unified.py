# SPDX-License-Identifier: Apache-2.0
"""Unified QZ1 model: sensory cognition and language in one trainable graph.

The original QZ1CognitiveBrain remains independently usable and contains no
language imports. This composition is the opt-in multimodal system boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn

from qmini.core.interface import BrainConfig, BrainOutput, SensoryPacket
from qmini.core.qz1_brain import QZ1CognitiveBrain
from .brain_memory_40m import (
    QZ1BrainMemory40M,
    QZ1BrainMemoryRun,
    QZ1BrainMemoryState,
)
from .v4 import QMiniLDLV4Config


@dataclass(frozen=True)
class QZ1UnifiedConfig:
    """Configuration for the single shared Brain + Language model."""

    brain_config: BrainConfig
    language_config: QMiniLDLV4Config
    brain_loss_weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.brain_config, BrainConfig):
            raise TypeError("brain_config must be a BrainConfig")
        if not isinstance(self.language_config, QMiniLDLV4Config):
            raise TypeError("language_config must be a QMiniLDLV4Config")
        if (
            isinstance(self.brain_loss_weight, bool)
            or not isinstance(self.brain_loss_weight, (int, float))
            or not math.isfinite(float(self.brain_loss_weight))
            or self.brain_loss_weight < 0.0
        ):
            raise ValueError("brain_loss_weight must be finite and non-negative")


@dataclass(frozen=True)
class QZ1UnifiedState:
    """Caller-owned state for both modalities, scoped to one active stream."""

    language: QZ1BrainMemoryState
    brain: dict[str, object]
    format: str = "qz1-unified-state-v1"


@dataclass(frozen=True)
class QZ1UnifiedOutput:
    """Outputs and independently inspectable losses from both model branches."""

    language: QZ1BrainMemoryRun
    brain: BrainOutput
    memory_state: QZ1UnifiedState
    language_loss: Optional[Tensor]
    brain_prediction_loss: Tensor
    loss: Optional[Tensor]


class QZ1UnifiedModel(nn.Module):
    """One multimodal model combining QZ1's 40M language core and Phase-1 Brain.

    Text and numeric streams must be explicitly aligned to the same [B,T]
    timeline. The text embedding is projected into the Brain's latent width;
    the Brain's latent output is projected back into the language model width
    and injected before its recurrent blocks. Both directions are trainable.

    This class does not add an Environment, simulator, task rules, or action
    executor. The sensory producer and any trusted action runtime stay external.
    """

    def __init__(
        self,
        config: QZ1UnifiedConfig,
        *,
        enforce_40m_budget: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(config, QZ1UnifiedConfig):
            raise TypeError("config must be a QZ1UnifiedConfig")
        if not isinstance(enforce_40m_budget, bool):
            raise TypeError("enforce_40m_budget must be boolean")
        self.config = config
        self.language_model = QZ1BrainMemory40M(
            config.language_config,
            enforce_40m_budget=enforce_40m_budget,
        )
        self.brain = QZ1CognitiveBrain(config.brain_config)

        language_width = config.language_config.model_dim
        brain_width = config.brain_config.d_model
        self.text_to_brain = nn.Sequential(
            nn.Linear(language_width, brain_width, bias=False),
            nn.LayerNorm(brain_width),
        )
        self.brain_to_text = nn.Sequential(
            nn.Linear(brain_width, language_width, bias=False),
            nn.LayerNorm(language_width),
        )
        # Small, learned residual gates keep cross-modal influence bounded at
        # initialization while allowing joint optimization to increase it.
        self.text_to_brain_gain = nn.Parameter(torch.tensor(0.05))
        self.brain_to_text_gain = nn.Parameter(torch.tensor(0.05))

    def parameter_count(self, *, trainable_only: bool = True) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad or not trainable_only
        )

    def initial_memory_state(self, batch_size: int) -> QZ1UnifiedState:
        """Create fresh, independent recurrent states for both branches."""
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")
        return QZ1UnifiedState(
            language=self.language_model.initial_memory_state(batch_size),
            brain=self.brain.initial_memory_state(batch_size),
        )

    def _validate_aligned_inputs(
        self, input_ids: Tensor, packet: SensoryPacket
    ) -> tuple[int, int]:
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B,T]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use torch.int32 or torch.int64")
        if not isinstance(packet, SensoryPacket):
            raise TypeError("sensory_packet must be a SensoryPacket")
        if not isinstance(packet.obs, Tensor) or packet.obs.ndim != 3:
            raise ValueError("sensory_packet.obs must have shape [B,T,D]")
        batch, time = input_ids.shape
        if batch <= 0 or time <= 0:
            raise ValueError("input_ids must have non-empty batch and time dimensions")
        if tuple(packet.obs.shape[:2]) != (batch, time):
            raise ValueError(
                "text and sensory streams must have the same aligned [B,T] dimensions"
            )
        if input_ids.device != self.language_model.core.token_embedding.weight.device:
            raise ValueError("input_ids and model parameters must share a device")
        # Validate token IDs before the shared embedding lookup below. Without
        # this guard, invalid IDs leak an implementation-level IndexError.
        self.language_model.core._validate_ids(input_ids, name="input_ids")
        return batch, time

    def forward(
        self,
        input_ids: Tensor,
        sensory_packet: SensoryPacket,
        *,
        labels: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        sensory_valid_mask: Optional[Tensor] = None,
        memory_state: Optional[QZ1UnifiedState] = None,
    ) -> QZ1UnifiedOutput:
        """Run both branches with two-way learned latent exchange.

        labels train next-token prediction. The Brain's self-supervised loss
        predicts next observations and vitals; episode and padding boundaries
        are masked by the Brain's own sequence-loss contract.
        """
        batch, time = self._validate_aligned_inputs(input_ids, sensory_packet)
        if memory_state is None:
            state = self.initial_memory_state(batch)
        else:
            if not isinstance(memory_state, QZ1UnifiedState):
                raise TypeError("memory_state must be a QZ1UnifiedState")
            if memory_state.format != "qz1-unified-state-v1":
                raise ValueError("unsupported unified recurrent-state format")
            state = memory_state

        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor) or tuple(attention_mask.shape) != (batch, time):
                raise ValueError("attention_mask must have shape [B,T]")
            if attention_mask.dtype != torch.bool or attention_mask.device != input_ids.device:
                raise TypeError("attention_mask must be boolean and share the input device")
            if not bool(attention_mask.all()):
                raise ValueError(
                    "QZ1 unified v1 requires unpadded aligned sequences; bucket equal-length records"
                )
        valid_mask = sensory_valid_mask
        if valid_mask is None:
            valid_mask = attention_mask
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (batch, time):
                raise ValueError("sensory_valid_mask must have shape [B,T]")
            if valid_mask.dtype != torch.bool or valid_mask.device != input_ids.device:
                raise TypeError("sensory_valid_mask must be boolean and share the input device")
            if not bool(valid_mask.all()):
                raise ValueError(
                    "QZ1 unified v1 does not freeze Brain state on masked timesteps; "
                    "use unpadded aligned sequences"
                )

        # Direction 1: text token representations provide context to the
        # non-verbal Brain without introducing tokenizer imports into qmini.
        token_features = self.language_model.core.token_embedding(
            input_ids.to(dtype=torch.long)
        )
        text_context = self.text_to_brain(token_features)
        text_context = torch.tanh(self.text_to_brain_gain) * text_context
        brain_output = self.brain(
            sensory_packet,
            memory_state=state.brain,
            latent_context=text_context,
        )

        # Direction 2: the Brain's time-aligned latent representation is
        # injected into language embeddings before any recurrent language
        # block, so it can affect both the current logits and returned memory.
        brain_context = self.brain_to_text(brain_output.latent_state)
        brain_context = torch.tanh(self.brain_to_text_gain) * brain_context
        language_run = self.language_model.forward_with_memory_state(
            input_ids,
            state.language,
            labels=labels,
            attention_mask=attention_mask,
            input_context=brain_context,
            episode_reset=sensory_packet.episode_reset,
        )

        brain_loss = self.brain.compute_sequence_self_supervised_loss(
            brain_output,
            sensory_packet,
            valid_mask=valid_mask,
        )
        language_loss = language_run.output.joint_loss
        if language_loss is None:
            language_loss = language_run.output.loss
        if language_loss is None:
            total_loss = self.config.brain_loss_weight * brain_loss
        else:
            total_loss = language_loss + self.config.brain_loss_weight * brain_loss

        next_state = QZ1UnifiedState(
            language=language_run.memory_state,
            brain=brain_output.memory_state,
        )
        return QZ1UnifiedOutput(
            language=language_run,
            brain=brain_output,
            memory_state=next_state,
            language_loss=language_loss,
            brain_prediction_loss=brain_loss,
            loss=total_loss,
        )

    def component_manifest(self) -> dict[str, object]:
        """Return the measured size and explicit module-boundary contract."""
        return {
            "architecture": "QZ1-Unified-Brain-Language-v1",
            "parameter_count": self.parameter_count(),
            "language_branch": self.language_model.component_manifest(),
            "cognitive_branch": {
                "architecture": "QZ1CognitiveBrain",
                "model_width": self.config.brain_config.d_model,
                "layers": self.config.brain_config.num_layers,
                "environment_included": False,
                "language_imports_in_standalone_package": False,
            },
            "cross_modal_fusion": {
                "direction_1": "token_embeddings_to_brain_latent",
                "direction_2": "brain_latent_to_language_input_embeddings",
                "alignment": "explicit_same_batch_and_timeline",
                "learned_residual_gates": True,
            },
            "training_objectives": [
                "causal_next_token_prediction",
                "brain_next_observation_prediction",
                "brain_next_vitals_prediction",
            ],
        }


__all__ = [
    "QZ1UnifiedConfig",
    "QZ1UnifiedModel",
    "QZ1UnifiedOutput",
    "QZ1UnifiedState",
]
