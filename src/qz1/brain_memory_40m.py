# SPDX-License-Identifier: Apache-2.0
"""40M-parameter, environment-independent QZ1 Brain + Memory model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from .v4 import QMiniLDLV4, QMiniLDLV4Config, QMiniLDLV4Output


TARGET_PARAMETERS = 40_000_000
EXPECTED_PARAMETER_COUNT = 39_989_240
MINIMUM_PARAMETERS = 39_900_000
MAXIMUM_PARAMETERS = 40_100_000
VOCAB_SIZE = 272


@dataclass(frozen=True)
class QZ1BrainMemoryState:
    """Versioned fast recurrent state, scoped to one active conversation batch."""

    format: str
    batch_size: Optional[int]
    layer_states: tuple[Optional[Tensor], ...]
    power_law_states: tuple[Optional[Tensor], ...] = ()
    model_fingerprint: Optional[str] = None

    def detach(self) -> "QZ1BrainMemoryState":
        return QZ1BrainMemoryState(
            format=self.format,
            batch_size=self.batch_size,
            layer_states=tuple(
                state.detach() if state is not None else None
                for state in self.layer_states
            ),
            power_law_states=tuple(
                state.detach() if state is not None else None
                for state in self.power_law_states
            ),
            model_fingerprint=self.model_fingerprint,
        )

    def state_dict(self) -> dict[str, object]:
        """Return a CPU-portable snapshot for application-owned session storage."""
        return {
            "format": self.format,
            "batch_size": self.batch_size,
            "layer_states": tuple(
                state.detach().cpu().clone() if state is not None else None
                for state in self.layer_states
            ),
            "power_law_states": tuple(
                state.detach().cpu().clone() if state is not None else None
                for state in self.power_law_states
            ),
            "model_fingerprint": self.model_fingerprint,
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, object]) -> "QZ1BrainMemoryState":
        """Restore a versioned state snapshot; the model validates dimensions."""
        legacy_required = {"format", "batch_size", "layer_states", "model_fingerprint"}
        current_required = legacy_required | {"power_law_states"}
        if not isinstance(payload, dict) or set(payload) not in (
            legacy_required, current_required
        ):
            raise ValueError("Brain+Memory state snapshot has an invalid schema")
        format_id = payload["format"]
        batch_size = payload["batch_size"]
        layers = payload["layer_states"]
        power_layers = payload.get("power_law_states", ())
        model_fingerprint = payload["model_fingerprint"]
        if not isinstance(format_id, str) or not format_id:
            raise ValueError("Brain+Memory state snapshot format is invalid")
        if model_fingerprint is not None and (
            not isinstance(model_fingerprint, str)
            or len(model_fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in model_fingerprint)
        ):
            raise ValueError("Brain+Memory state snapshot model fingerprint is invalid")
        if batch_size is not None and (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("Brain+Memory state snapshot batch size is invalid")
        if not isinstance(layers, (tuple, list)):
            raise TypeError("Brain+Memory state snapshot layers must be a sequence")
        if not isinstance(power_layers, (tuple, list)):
            raise TypeError("Brain+Memory power-law state snapshot must be a sequence")
        for name, values in (("layer", layers), ("power-law layer", power_layers)):
            for index, tensor in enumerate(values):
                if tensor is not None:
                    if not isinstance(tensor, Tensor) or not torch.is_floating_point(tensor):
                        raise TypeError(
                            f"Brain+Memory {name} state snapshot {index} must be a floating tensor or None"
                        )
                    if not bool(torch.isfinite(tensor).all()):
                        raise ValueError(
                            f"Brain+Memory {name} state snapshot {index} contains NaN or Inf"
                        )
        return cls(
            format=format_id,
            batch_size=batch_size,
            layer_states=tuple(layers),
            power_law_states=tuple(power_layers),
            model_fingerprint=model_fingerprint,
        )

    def to(self, device) -> "QZ1BrainMemoryState":
        return QZ1BrainMemoryState(
            format=self.format,
            batch_size=self.batch_size,
            layer_states=tuple(
                state.to(device=device) if state is not None else None
                for state in self.layer_states
            ),
            power_law_states=tuple(
                state.to(device=device) if state is not None else None
                for state in self.power_law_states
            ),
            model_fingerprint=self.model_fingerprint,
        )


@dataclass(frozen=True)
class QZ1BrainMemoryRun:
    """Model outputs paired with the next caller-owned memory state."""

    output: QMiniLDLV4Output
    memory_state: QZ1BrainMemoryState


def qz1_40m_config(*, vocab_size: int = VOCAB_SIZE) -> QMiniLDLV4Config:
    """Return the fixed-width 40M architecture configuration.

    The tokenizer is UTF-8 byte-level with 16 structural tokens.  The model
    has 16 recurrent Cayley-Delta blocks.  A 1,268-wide SwiGLU hidden path in
    each block places the instantiated parameter count close to 40 million.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 272:
        raise ValueError("vocab_size must be an integer >= 272")
    return QMiniLDLV4Config(
        vocab_size=vocab_size,
        model_dim=512,
        num_layers=16,
        num_heads=8,
        key_dim=32,
        value_dim=32,
        ffn_multiplier=1268 / 512,
        dropout=0.0,
        alpha_max=0.999,
        alpha_init=0.95,
        omega_max=4.0,
        register_count=32,
        numeric_max_digits=128,
        power_law_poles=0,
        tie_embeddings=True,
        debug_checks=False,
    )


class QZ1BrainMemory40M(QMiniLDLV4):
    """Integrated conversational Brain with trainable internal fast memory.

    Brain components (causal recurrent representation, language head,
    cognitive controller, and exact-number encoder) and memory update
    parameters are one nn.Module and one checkpoint.  The per-layer recurrent
    values are explicitly returned to the caller: callers carry them between
    chunks/turns when desired and reset them between independent conversations.
    No environment, simulator, Gym API, task rules, or external world model is
    imported or instantiated here.
    """

    MEMORY_STATE_FORMAT = "qz1-brain-memory-state-v2"

    def __init__(
        self,
        config: Optional[QMiniLDLV4Config] = None,
        *,
        enforce_40m_budget: bool = True,
    ) -> None:
        selected = qz1_40m_config() if config is None else config
        super().__init__(selected)
        # Set only by a verified package/checkpoint loader. Arbitrary direct
        # model instances use None and cannot silently accept packaged state.
        self.session_fingerprint: Optional[str] = None
        if enforce_40m_budget:
            count = self.parameter_count()
            if config is None and count != EXPECTED_PARAMETER_COUNT:
                raise ValueError(
                    "default 40M architecture parameter count drifted: "
                    f"{count:,} != {EXPECTED_PARAMETER_COUNT:,}"
                )
            if not MINIMUM_PARAMETERS <= count <= MAXIMUM_PARAMETERS:
                raise ValueError(
                    "configured model is outside the 40M parameter budget: "
                    f"{count:,} not in [{MINIMUM_PARAMETERS:,}, {MAXIMUM_PARAMETERS:,}]"
                )

    def initial_memory_state(
        self, batch_size: Optional[int] = None
    ) -> "QZ1BrainMemoryState":
        """Create a versioned, empty caller-owned state for a new conversation."""
        if batch_size is not None and (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer when supplied")
        return QZ1BrainMemoryState(
            format=self.MEMORY_STATE_FORMAT,
            batch_size=batch_size,
            layer_states=(None,) * self.config.num_layers,
            power_law_states=(
                (None,) * self.config.num_layers
                if self.config.power_law_poles > 0 else ()
            ),
            model_fingerprint=self.session_fingerprint,
        )

    def reset_memory_state(
        self, batch_size: Optional[int] = None
    ) -> "QZ1BrainMemoryState":
        """Reset fast memory without changing any learned model parameter."""
        return self.initial_memory_state(batch_size)

    def forward_with_memory_state(
        self,
        input_ids,
        memory_state: Optional["QZ1BrainMemoryState"] = None,
        *,
        labels=None,
        attention_mask=None,
        input_context=None,
        episode_reset=None,
        validate_input_ids: bool = True,
        validate_attention_mask: bool = True,
    ) -> "QZ1BrainMemoryRun":
        """Run the Brain while explicitly carrying its versioned memory state."""
        batch_size = int(input_ids.shape[0]) if getattr(input_ids, "ndim", 0) == 2 else 0
        state = (
            self.initial_memory_state(batch_size)
            if memory_state is None else memory_state
        )
        if not isinstance(validate_input_ids, bool):
            raise TypeError("validate_input_ids must be boolean")
        if not isinstance(validate_attention_mask, bool):
            raise TypeError("validate_attention_mask must be boolean")
        if not isinstance(state, QZ1BrainMemoryState):
            raise TypeError("memory_state must be a QZ1BrainMemoryState")
        if state.format != self.MEMORY_STATE_FORMAT:
            raise ValueError("unsupported Brain+Memory state format")
        if state.model_fingerprint != self.session_fingerprint:
            raise ValueError(
                "Brain+Memory session state belongs to a different model checkpoint"
            )
        if state.batch_size is not None and state.batch_size != batch_size:
            raise ValueError("Brain+Memory state batch size mismatch")
        if len(state.layer_states) != self.config.num_layers:
            raise ValueError("Brain+Memory state layer count mismatch")
        expected_power_layers = (
            self.config.num_layers if self.config.power_law_poles > 0 else 0
        )
        if len(state.power_law_states) != expected_power_layers:
            raise ValueError("Brain+Memory power-law state layer count mismatch")
        for index, tensor in enumerate(state.layer_states):
            if tensor is None:
                continue
            expected = (
                batch_size,
                self.config.num_heads,
                self.config.value_dim,
                self.config.key_dim,
            )
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected:
                raise ValueError(
                    f"memory state layer {index} must have shape {expected}"
                )
            if tensor.device != self.core.token_embedding.weight.device:
                raise ValueError(f"memory state layer {index} is on the wrong device")
            if not torch.is_floating_point(tensor):
                raise TypeError(f"memory state layer {index} must be floating point")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"memory state layer {index} contains NaN or Inf")

        expected_power_shape = (
            batch_size,
            self.config.power_law_poles,
            self.config.num_heads,
            self.config.value_dim,
            self.config.key_dim,
        )
        for index, tensor in enumerate(state.power_law_states):
            if tensor is None:
                continue
            if not isinstance(tensor, Tensor) or tuple(tensor.shape) != expected_power_shape:
                raise ValueError(
                    f"power-law memory state layer {index} must have shape {expected_power_shape}"
                )
            if tensor.device != self.core.token_embedding.weight.device:
                raise ValueError(
                    f"power-law memory state layer {index} is on the wrong device"
                )
            if not torch.is_floating_point(tensor):
                raise TypeError(
                    f"power-law memory state layer {index} must be floating point"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(
                    f"power-law memory state layer {index} contains NaN or Inf"
                )

        output = super().forward(
            input_ids,
            labels=labels,
            initial_states=state.layer_states,
            initial_power_law_states=(
                state.power_law_states
                if self.config.power_law_poles > 0 else None
            ),
            return_states=True,
            attention_mask=attention_mask,
            input_context=input_context,
            episode_reset=episode_reset,
            validate_input_ids=validate_input_ids,
            validate_attention_mask=validate_attention_mask,
        )
        if output.states is None:
            raise RuntimeError("the QZ1 core did not return recurrent memory states")
        next_state = QZ1BrainMemoryState(
            format=self.MEMORY_STATE_FORMAT,
            batch_size=batch_size,
            layer_states=tuple(output.states),
            power_law_states=(
                tuple(output.power_law_states)
                if output.power_law_states is not None else ()
            ),
            model_fingerprint=self.session_fingerprint,
        )
        return QZ1BrainMemoryRun(output=output, memory_state=next_state)

    @property
    def memory_state_bytes_per_stream_fp32(self) -> int:
        """Upper-bound bytes for dense per-layer [H,V,K] float32 states."""
        elements = (
            self.config.num_layers
            * self.config.num_heads
            * self.config.value_dim
            * self.config.key_dim
        )
        return elements * 4

    def component_manifest(self) -> dict[str, object]:
        """Describe the model boundary and recurrent-memory contract."""
        return {
            "architecture": "QZ1-Brain-Memory-40M",
            "brain": {
                "backbone": "attention-free recurrent QZ1 causal model",
                "layers": self.config.num_layers,
                "model_width": self.config.model_dim,
                "language_head": "tied token embedding/output weights",
                "cognitive_controller": [
                    "THINK", "CALL_ALU", "EMIT",
                    "opcode", "src1", "src2", "dst",
                ],
                "exact_number_encoder": True,
            },
            "internal_memory": {
                "kind": "BlockCayleyDeltaMemory",
                "heads_per_layer": self.config.num_heads,
                "key_dim": self.config.key_dim,
                "value_dim": self.config.value_dim,
                "state_format": self.MEMORY_STATE_FORMAT,
                "state_is_caller_owned": True,
                "fp32_state_bytes_per_stream": self.memory_state_bytes_per_stream_fp32,
                "reset_between_conversations": True,
            },
            "environment": {
                "included": False,
                "connection": "external adapter added in a later phase",
            },
        }


def build_qz1_40m_model(
    *,
    seed: int = 3407,
    config: Optional[QMiniLDLV4Config] = None,
    enforce_40m_budget: bool = True,
) -> QZ1BrainMemory40M:
    """Build the model deterministically on CPU, independent of accelerators."""
    import torch

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not isinstance(enforce_40m_budget, bool):
        raise TypeError("enforce_40m_budget must be boolean")
    # Keep deterministic initialization local to this builder; a helper
    # must not silently change the caller's global random-number stream.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(seed)
        model = QZ1BrainMemory40M(
            config=config,
            enforce_40m_budget=enforce_40m_budget,
        )
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise RuntimeError("CPU builder allocated a model parameter away from CPU")
    return model


__all__ = [
    "EXPECTED_PARAMETER_COUNT",
    "MAXIMUM_PARAMETERS",
    "MINIMUM_PARAMETERS",
    "TARGET_PARAMETERS",
    "VOCAB_SIZE",
    "QZ1BrainMemory40M",
    "QZ1BrainMemoryRun",
    "QZ1BrainMemoryState",
    "build_qz1_40m_model",
    "qz1_40m_config",
]
