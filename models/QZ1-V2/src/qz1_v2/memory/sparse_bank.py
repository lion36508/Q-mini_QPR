# SPDX-License-Identifier: Apache-2.0
"""Event-frozen sparse-bank delta memory reference implementation.

This is one isolated V2 ZAME research primitive, not a complete ZAME-6 system.
For each token, a learned router selects K banks out of M. Only those banks
are read and updated; every inactive bank is copied through unchanged and is
not decayed. The state has fixed shape [B, M, H, V, Kdim], independent of the
number of processed tokens.

The recurrence for each selected bank is:
    r = S k
    S' = alpha * (S - beta * r k^T) + beta * v k^T

With unit-normalized k and beta=1, S'k=v up to floating-point rounding.
This is a dense reference implementation of sparse bank activation, not a
claim that every backend skips inactive-bank DRAM reads or achieves O(1) total
memory: state is O(M*H*V*Kdim), independent of sequence length.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SparseBankDeltaMemory(nn.Module):
    """Top-k event-frozen banked delta memory.

    Args:
        model_dim: Input/output feature dimension.
        num_banks: Number of independent memory banks (M).
        active_banks: Number of banks selected per token (K <= M).
        num_heads: Independent memory heads.
        key_dim: Key/query width per head.
        value_dim: Value width per head.
        alpha_max: Strict upper bound for selected-bank decay, in (0, 1).
        alpha_init: Initial selected-bank decay, in (0, alpha_max).
        beta_init: Initial delta write strength, in (0, 2).
        temperature: Positive router softmax temperature.
        eps: Numerical floor for vector normalization.
        debug_checks: Reject non-finite inputs and states.

    Inputs:
        hidden: [B, T, model_dim]
        initial_state (optional): [B, M, H, value_dim, key_dim]

    Outputs:
        output: [B, T, model_dim]
        state (when return_state=True): [B, M, H, value_dim, key_dim]
    """

    def __init__(
        self,
        model_dim: int,
        *,
        num_banks: int = 16,
        active_banks: int = 2,
        num_heads: int = 1,
        key_dim: int = 32,
        value_dim: int = 32,
        alpha_max: float = 0.999,
        alpha_init: float = 0.95,
        beta_init: float = 1.0,
        temperature: float = 1.0,
        eps: float = 1e-6,
        debug_checks: bool = False,
    ) -> None:
        super().__init__()
        for value, name in (
            (model_dim, "model_dim"),
            (num_banks, "num_banks"),
            (active_banks, "active_banks"),
            (num_heads, "num_heads"),
            (key_dim, "key_dim"),
            (value_dim, "value_dim"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        for value, name in (
            (alpha_max, "alpha_max"),
            (alpha_init, "alpha_init"),
            (beta_init, "beta_init"),
            (temperature, "temperature"),
            (eps, "eps"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if active_banks > num_banks:
            raise ValueError("active_banks cannot exceed num_banks")
        if not 0.0 < alpha_init < alpha_max < 1.0:
            raise ValueError("require 0 < alpha_init < alpha_max < 1")
        if not 0.0 < beta_init < 2.0:
            raise ValueError("beta_init must be in (0, 2)")
        if temperature <= 0.0 or eps <= 0.0:
            raise ValueError("temperature and eps must be positive")
        if not isinstance(debug_checks, bool):
            raise TypeError("debug_checks must be a boolean")

        self.model_dim = model_dim
        self.num_banks = num_banks
        self.active_banks = active_banks
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.alpha_max = float(alpha_max)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.debug_checks = debug_checks

        self.query_projection = nn.Linear(model_dim, num_heads * key_dim, bias=False)
        self.key_projection = nn.Linear(model_dim, num_heads * key_dim, bias=False)
        self.value_projection = nn.Linear(model_dim, num_heads * value_dim, bias=False)
        self.router = nn.Linear(model_dim, num_banks, bias=True)
        self.gate_projection = nn.Linear(model_dim, num_heads * 2, bias=True)
        self.output_projection = nn.Linear(num_heads * value_dim, model_dim, bias=False)

        alpha_probability = alpha_init / alpha_max
        alpha_logit = math.log(alpha_probability / (1.0 - alpha_probability))
        beta_probability = beta_init / 2.0
        beta_logit = math.log(beta_probability / (1.0 - beta_probability))
        nn.init.zeros_(self.gate_projection.weight)
        with torch.no_grad():
            self.gate_projection.bias.view(num_heads, 2)[:, 0].fill_(alpha_logit)
            self.gate_projection.bias.view(num_heads, 2)[:, 1].fill_(beta_logit)

    @staticmethod
    def _stable_linear(layer: nn.Linear, inputs: Tensor) -> Tensor:
        """Use fp32 accumulation for low-precision inputs; preserve fp64."""
        dtype = (
            torch.float64
            if inputs.dtype == torch.float64 or layer.weight.dtype == torch.float64
            else torch.float32
        )
        bias = None if layer.bias is None else layer.bias.to(dtype=dtype)
        return F.linear(
            inputs.to(dtype=dtype),
            layer.weight.to(dtype=dtype),
            bias,
        )

    def _safe_unit(self, tensor: Tensor, *, name: str) -> Tensor:
        scale = tensor.abs().amax(dim=-1, keepdim=True)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} contains NaN or Inf")
        if self.debug_checks:
            if bool((scale <= self.eps).any()):
                raise ValueError(f"{name} contains a zero or near-zero vector")
        scaled = tensor / scale.clamp_min(self.eps)
        norm = torch.linalg.vector_norm(scaled, ord=2, dim=-1, keepdim=True)
        unit = scaled / norm.clamp_min(self.eps)
        fallback = torch.zeros_like(unit)
        fallback[..., 0] = 1.0
        return torch.where(scale <= self.eps, fallback, unit)

    def _route(self, hidden_t: Tensor) -> tuple[Tensor, Tensor]:
        """Return differentiable top-k routing weights and discrete bank IDs."""
        logits = self._stable_linear(self.router, hidden_t)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("router logits contain NaN or Inf")
        # Stable sort gives deterministic lower-index tie breaking. torch.topk
        # does not promise a stable order for exactly tied bank scores.
        indices = torch.argsort(
            logits, dim=-1, descending=True, stable=True
        )[:, :self.active_banks]
        selected_logits = logits.gather(dim=-1, index=indices)
        weights = torch.softmax(selected_logits / self.temperature, dim=-1)
        return weights, indices

    def _validate(
        self,
        hidden: Tensor,
        initial_state: Optional[Tensor],
    ) -> tuple[int, int, torch.dtype]:
        if not isinstance(hidden, Tensor):
            raise TypeError("hidden must be a torch.Tensor")
        if hidden.ndim != 3 or hidden.shape[-1] != self.model_dim:
            raise ValueError(f"hidden must have shape [batch, time, {self.model_dim}]")
        if not torch.is_floating_point(hidden):
            raise TypeError("hidden must use a floating-point dtype")
        if hidden.device != self.router.weight.device:
            raise ValueError("hidden and module parameters must share a device")
        batch, time, _ = hidden.shape
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("hidden contains NaN or Inf")
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        if initial_state is not None:
            if not isinstance(initial_state, Tensor):
                raise TypeError("initial_state must be a tensor")
            expected = (
                batch, self.num_banks, self.num_heads, self.value_dim, self.key_dim
            )
            if tuple(initial_state.shape) != expected:
                raise ValueError(f"initial_state shape must be {expected}")
            if initial_state.device != hidden.device:
                raise ValueError("initial_state and hidden must share a device")
            if not torch.is_floating_point(initial_state):
                raise TypeError("initial_state must be floating point")
            if initial_state.dtype == torch.float64:
                dtype = torch.float64
            if not bool(torch.isfinite(initial_state).all()):
                raise ValueError("initial_state contains NaN or Inf")
        return batch, time, dtype

    def forward(
        self,
        hidden: Tensor,
        *,
        initial_state: Optional[Tensor] = None,
        return_state: bool = False,
        valid_mask: Optional[Tensor] = None,
    ):
        batch, time, work_dtype = self._validate(hidden, initial_state)
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (batch, time):
                raise ValueError(f"valid_mask must have shape {(batch, time)}")
            if valid_mask.dtype != torch.bool or valid_mask.device != hidden.device:
                raise TypeError("valid_mask must be boolean and share hidden device")
            if not bool(valid_mask.any(dim=1).all()):
                raise ValueError("each sequence must contain at least one valid token")
        state_shape = (
            batch, self.num_banks, self.num_heads, self.value_dim, self.key_dim
        )
        if initial_state is None:
            state = torch.zeros(state_shape, device=hidden.device, dtype=work_dtype)
        else:
            state = initial_state.to(dtype=work_dtype)
            if self.debug_checks and not bool(torch.isfinite(state).all()):
                raise ValueError("initial_state contains NaN or Inf")

        if time == 0:
            output = hidden.new_empty((batch, 0, self.model_dim))
            return (output, state) if return_state else output

        query = self._stable_linear(self.query_projection, hidden).reshape(
            batch, time, self.num_heads, self.key_dim
        ).to(dtype=work_dtype)
        key = self._stable_linear(self.key_projection, hidden).reshape(
            batch, time, self.num_heads, self.key_dim
        ).to(dtype=work_dtype)
        value = torch.tanh(
            self._stable_linear(self.value_projection, hidden).reshape(
                batch, time, self.num_heads, self.value_dim
            ).to(dtype=work_dtype)
        )
        gates = self._stable_linear(self.gate_projection, hidden).reshape(
            batch, time, self.num_heads, 2
        ).to(dtype=work_dtype)
        alpha = self.alpha_max * torch.sigmoid(gates[..., 0])
        beta = 2.0 * torch.sigmoid(gates[..., 1])

        query = self._safe_unit(query, name="query")
        key = self._safe_unit(key, name="key")
        outputs: list[Tensor] = []
        for step in range(time):
            route_weights, bank_ids = self._route(hidden[:, step].to(dtype=work_dtype))
            gather_index = bank_ids[:, :, None, None, None].expand(
                batch, self.active_banks, self.num_heads, self.value_dim, self.key_dim
            )
            selected = state.gather(dim=1, index=gather_index)

            key_t = key[:, step]
            query_t = query[:, step]
            value_t = value[:, step]
            projected = torch.einsum("bmhvk,bhk->bmhv", selected, key_t)
            alpha_t = alpha[:, step].unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            beta_t = beta[:, step].unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            key_outer = key_t.unsqueeze(1).unsqueeze(-2)
            value_outer = value_t.unsqueeze(1).unsqueeze(-1)
            updated = alpha_t * (
                selected - beta_t * projected.unsqueeze(-1) * key_outer
            ) + beta_t * value_outer * key_outer

            # Scatter only the selected banks. All inactive banks are exactly
            # unchanged; importantly, no all-bank decay is applied here.
            candidate_state = state.scatter(dim=1, index=gather_index, src=updated)
            if valid_mask is None:
                state = candidate_state
            else:
                active = valid_mask[:, step].view(batch, 1, 1, 1, 1)
                state = torch.where(active, candidate_state, state)

            selected_after = state.gather(dim=1, index=gather_index)
            read_selected = torch.einsum(
                "bmhvk,bhk->bmhv", selected_after, query_t
            )
            read = (
                read_selected * route_weights.unsqueeze(-1).unsqueeze(-1)
            ).sum(dim=1)
            projected_output = self._stable_linear(
                self.output_projection,
                read.reshape(batch, self.num_heads * self.value_dim),
            )
            outputs.append(projected_output.to(dtype=hidden.dtype))

        output = torch.stack(outputs, dim=1)
        if self.debug_checks:
            if not bool(torch.isfinite(output).all()) or not bool(torch.isfinite(state).all()):
                raise FloatingPointError("sparse-bank memory produced NaN or Inf")
        return (output, state) if return_state else output
