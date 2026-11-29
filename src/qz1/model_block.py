# SPDX-License-Identifier: Apache-2.0
"""Attention-free Q-Mini-LDL model block built around recurrent delta memory."""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .torch_memory import BlockCayleyDeltaMemory


class QMiniLDLBlock(nn.Module):
    """Pre-norm recurrent-memory block with a token-wise SwiGLU feed-forward path.

    Input/output:
        hidden: [batch, time, model_dim]

    There is deliberately no self-attention module. Cross-token interaction is
    provided by the causal fast-memory recurrence; the SwiGLU path is
    position-wise.
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        key_dim: int,
        value_dim: int,
        *,
        ffn_multiplier: float = 2.0,
        dropout: float = 0.0,
        alpha_max: float = 0.999,
        alpha_init: float = 0.95,
        omega_max: float = 4.0,
        eps: float = 1e-6,
        debug_checks: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(model_dim, bool) or not isinstance(model_dim, int) or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if isinstance(ffn_multiplier, bool) or not isinstance(ffn_multiplier, (int, float)):
            raise TypeError("ffn_multiplier must be numeric")
        if not math.isfinite(float(ffn_multiplier)) or ffn_multiplier <= 0.0:
            raise ValueError("ffn_multiplier must be finite and greater than zero")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be numeric")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        hidden_ffn_dim = max(1, int(round(model_dim * ffn_multiplier)))

        self.memory_norm = nn.LayerNorm(model_dim)
        self.query_projection = nn.Linear(model_dim, num_heads * key_dim, bias=False)
        self.key_projection = nn.Linear(model_dim, num_heads * key_dim, bias=False)
        self.value_projection = nn.Linear(model_dim, num_heads * value_dim, bias=False)
        self.memory = BlockCayleyDeltaMemory(
            num_heads,
            key_dim,
            value_dim,
            alpha_max=alpha_max,
            alpha_init=alpha_init,
            omega_max=omega_max,
            eps=eps,
            debug_checks=debug_checks,
        )
        self.memory_output = nn.Linear(num_heads * value_dim, model_dim, bias=False)

        self.ffn_norm = nn.LayerNorm(model_dim)
        self.ffn_gate_up = nn.Linear(model_dim, 2 * hidden_ffn_dim)
        self.ffn_output = nn.Linear(hidden_ffn_dim, model_dim)
        self.dropout = nn.Dropout(dropout)


    def inject_exact(
        self,
        feature: Tensor,
        *,
        initial_state: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Inject one external feature using an exact beta=1 memory write."""
        if not isinstance(feature, Tensor):
            raise TypeError("feature must be a torch.Tensor")
        if feature.ndim != 2 or feature.shape[-1] != self.model_dim:
            raise ValueError(f"feature must have shape [batch, {self.model_dim}]")
        if feature.device != self.memory_norm.weight.device:
            raise ValueError("feature and block parameters must share a device")
        if not torch.is_floating_point(feature):
            raise TypeError("feature must use a floating-point dtype")

        batch = feature.shape[0]
        hidden = feature.unsqueeze(1)
        normalized = self.memory_norm(hidden)
        query = self.query_projection(normalized).reshape(
            batch, self.num_heads, self.key_dim
        )
        key = self.key_projection(normalized).reshape(
            batch, self.num_heads, self.key_dim
        )
        value = self.value_projection(normalized).reshape(
            batch, self.num_heads, self.value_dim
        )
        memory_output, final_state = self.memory.write_exact(
            key, value, query=query, initial_state=initial_state
        )
        memory_output = memory_output.reshape(batch, self.num_heads * self.value_dim)
        hidden = feature + self.dropout(self.memory_output(memory_output))
        gate, up = self.ffn_gate_up(self.ffn_norm(hidden)).chunk(2, dim=-1)
        hidden = hidden + self.dropout(self.ffn_output(F.silu(gate) * up))
        return hidden, final_state


    def forward(
        self,
        hidden: Tensor,
        *,
        initial_state: Optional[Tensor] = None,
        return_state: bool = False,
    ):
        if not isinstance(hidden, Tensor):
            raise TypeError("hidden must be a torch.Tensor")
        if hidden.ndim != 3 or hidden.shape[-1] != self.model_dim:
            raise ValueError(
                f"hidden must have shape [batch, time, {self.model_dim}]"
            )
        if hidden.device != self.memory_norm.weight.device:
            raise ValueError("hidden and model parameters must be on the same device")
        if not torch.is_floating_point(hidden):
            raise TypeError("hidden must use a floating-point dtype")

        batch, time, _ = hidden.shape
        normalized = self.memory_norm(hidden)
        query = self.query_projection(normalized).reshape(
            batch, time, self.num_heads, self.key_dim
        )
        key = self.key_projection(normalized).reshape(
            batch, time, self.num_heads, self.key_dim
        )
        value = self.value_projection(normalized).reshape(
            batch, time, self.num_heads, self.value_dim
        )

        memory_result = self.memory(
            query,
            key,
            value,
            initial_state=initial_state,
            return_state=return_state,
        )
        if return_state:
            memory_output, final_state = memory_result
        else:
            memory_output = memory_result

        memory_output = memory_output.reshape(batch, time, self.num_heads * self.value_dim)
        hidden = hidden + self.dropout(self.memory_output(memory_output))

        gate, up = self.ffn_gate_up(self.ffn_norm(hidden)).chunk(2, dim=-1)
        hidden = hidden + self.dropout(self.ffn_output(F.silu(gate) * up))

        return (hidden, final_state) if return_state else hidden
