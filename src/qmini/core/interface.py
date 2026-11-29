# SPDX-License-Identifier: Apache-2.0
"""Environment-agnostic sensory/motor contracts for the Phase 1 brain."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from torch import Tensor


@dataclass(frozen=True)
class SensoryPacket:
    """One batch of continuous observations and previous motor feedback.

    Every signal is numeric and domain-neutral. The environment that produces
    these tensors is deliberately outside this package.
    """

    obs: Tensor
    prev_action: Tensor
    vitals: Tensor
    alu_feedback: Optional[Tensor] = None
    episode_reset: Optional[Tensor] = None


@dataclass(frozen=True)
class BrainOutput:
    """Typed output socket from the standalone cognitive model."""

    pred_next_obs: Tensor
    pred_next_vit: Tensor
    action_logits: Tensor
    exec_policy: Tensor
    alu_cmd_logits: dict[str, Tensor]
    uncertainty: Tensor
    latent_state: Tensor
    memory_state: dict[str, object]
    aux_losses: dict[str, Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class BrainConfig:
    """Shape and ablation configuration for QZ1CognitiveBrain.

    The language bridge is intentionally prohibited from the Phase 1 brain.
    Instantiate LanguageBridge independently only in the later language phase.
    """

    d_obs: int
    d_act: int
    d_vit: int
    d_alu: int = 16
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    key_dim: int = 16
    value_dim: int = 16
    ffn_multiplier: float = 2.0
    dropout: float = 0.0
    alpha_max: float = 0.999
    alpha_init: float = 0.95
    omega_max: float = 4.0
    multi_pole_count: int = 4
    topology_diffusion_steps: int = 1
    contact_steps: int = 3
    contact_step_size: float = 0.04
    contact_gamma_init: float = 0.15
    sleep_capacity: int = 128
    register_count: int = 32
    max_integer_bits: int = 256
    enable_multi_pole: bool = False
    enable_neuromod: bool = True
    enable_topological: bool = False
    enable_contact_loop: bool = False
    enable_language_bridge: bool = False
    debug_checks: bool = False

    def __post_init__(self) -> None:
        integer_fields = (
            "d_obs", "d_act", "d_vit", "d_alu", "d_model", "num_layers",
            "num_heads", "key_dim", "value_dim", "multi_pole_count",
            "topology_diffusion_steps", "contact_steps", "sleep_capacity",
            "register_count", "max_integer_bits",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0 and name != "topology_diffusion_steps":
                raise ValueError(f"{name} must be positive")
            if name == "topology_diffusion_steps" and value < 0:
                raise ValueError("topology_diffusion_steps must be non-negative")

        if self.multi_pole_count > 32:
            raise ValueError("multi_pole_count must be in [1, 32]")
        if not 1 <= self.sleep_capacity <= 128:
            raise ValueError("sleep_capacity must be in [1, 128]")
        if self.register_count < 2:
            raise ValueError("register_count must be at least 2")
        if not 1 <= self.max_integer_bits <= 4096:
            raise ValueError("max_integer_bits must be in [1, 4096]")
        if not 1 <= self.contact_steps <= 32:
            raise ValueError("contact_steps must be in [1, 32]")
        if not 0.0 < self.alpha_init < self.alpha_max < 1.0:
            raise ValueError("require 0 < alpha_init < alpha_max < 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 < self.ffn_multiplier:
            raise ValueError("ffn_multiplier must be positive")
        if not 0.0 < self.omega_max:
            raise ValueError("omega_max must be positive")
        if not 0.0 < self.contact_step_size <= 0.1:
            raise ValueError("contact_step_size must be in (0, 0.1]")
        if not 0.0 < self.contact_gamma_init < 2.0:
            raise ValueError("contact_gamma_init must be in (0, 2)")
        for name in (
            "enable_multi_pole", "enable_neuromod", "enable_topological",
            "enable_contact_loop", "enable_language_bridge", "debug_checks",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean")
        if self.enable_language_bridge:
            raise ValueError(
                "Phase 1 forbids an attached language bridge; instantiate "
                "qmini.bridge.LanguageBridge separately in the later language phase"
            )
