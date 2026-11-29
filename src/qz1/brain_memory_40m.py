# SPDX-License-Identifier: Apache-2.0
"""40M-parameter, environment-independent QZ1 Brain + Memory model."""

from __future__ import annotations

from typing import Optional

from .v4 import QMiniLDLV4, QMiniLDLV4Config


TARGET_PARAMETERS = 40_000_000
EXPECTED_PARAMETER_COUNT = 39_989_240
MINIMUM_PARAMETERS = 39_900_000
MAXIMUM_PARAMETERS = 40_100_000
VOCAB_SIZE = 272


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

    MEMORY_STATE_FORMAT = "qz1-brain-memory-state-v1"

    def __init__(
        self,
        config: Optional[QMiniLDLV4Config] = None,
        *,
        enforce_40m_budget: bool = True,
    ) -> None:
        selected = qz1_40m_config() if config is None else config
        super().__init__(selected)
        if enforce_40m_budget:
            count = self.parameter_count()
            if not MINIMUM_PARAMETERS <= count <= MAXIMUM_PARAMETERS:
                raise ValueError(
                    "configured model is outside the 40M parameter budget: "
                    f"{count:,} not in [{MINIMUM_PARAMETERS:,}, {MAXIMUM_PARAMETERS:,}]"
                )

    def initial_memory_state(self) -> tuple[None, ...]:
        """Return empty per-layer fast-memory state for a fresh conversation."""
        return (None,) * self.config.num_layers

    def reset_memory_state(self) -> tuple[None, ...]:
        """Explicitly reset fast memory without changing learned parameters."""
        return self.initial_memory_state()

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
) -> QZ1BrainMemory40M:
    """Build the model deterministically on CPU, independent of accelerators."""
    import torch

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    torch.manual_seed(seed)
    model = QZ1BrainMemory40M(config=config)
    return model.to(device=torch.device("cpu"))


__all__ = [
    "EXPECTED_PARAMETER_COUNT",
    "MAXIMUM_PARAMETERS",
    "MINIMUM_PARAMETERS",
    "TARGET_PARAMETERS",
    "VOCAB_SIZE",
    "QZ1BrainMemory40M",
    "build_qz1_40m_model",
    "qz1_40m_config",
]
