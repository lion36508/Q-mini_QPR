# SPDX-License-Identifier: Apache-2.0
"""Bounded power-law-inspired multi-pole delta memory for Q-Mini-LDL.

This is a separate optional recurrent branch. It does not replace or modify
BlockCayleyDeltaMemory. The finite exponential mixture is a power-law-inspired
approximation over a bounded time-scale range, not an exact power-law kernel.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn


class PowerLawMultiPoleMemory(nn.Module):
    """A bank of log-spaced exponential memories mixed by a learned exponent.

    Input:
        hidden: [B, T, model_dim]
        initial_state: [B, P, H, value_dim, key_dim]

    Output:
        output: [B, T, model_dim]
        final_state (optional): [B, P, H, value_dim, key_dim]

    Each pole p has a fixed positive rate lambda_p. A bounded input-dependent
    step dt_t sets alpha_{t,p} = exp(-lambda_p * dt_t). Since float32 rounds
    exp(-1e-8) to 1, alpha is clamped to at most 1 - contraction_floor. This
    explicit numeric floor preserves strict contraction at the slowest pole.
    """

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        key_dim: int,
        value_dim: int,
        *,
        num_poles: int = 4,
        lambda_min: float = 1e-4,
        lambda_max: float = 0.5,
        delta_min: float = 1e-4,
        delta_max: float = 5.0,
        gamma_min: float = 0.05,
        gamma_max: float = 0.95,
        contraction_floor: float = 1e-6,
        eps: float = 1e-6,
        debug_checks: bool = False,
    ) -> None:
        super().__init__()
        for value, name in (
            (model_dim, "model_dim"),
            (num_heads, "num_heads"),
            (key_dim, "key_dim"),
            (value_dim, "value_dim"),
            (num_poles, "num_poles"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        for value, name in (
            (lambda_min, "lambda_min"),
            (lambda_max, "lambda_max"),
            (delta_min, "delta_min"),
            (delta_max, "delta_max"),
            (gamma_min, "gamma_min"),
            (gamma_max, "gamma_max"),
            (contraction_floor, "contraction_floor"),
            (eps, "eps"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 < lambda_min <= lambda_max:
            raise ValueError("require 0 < lambda_min <= lambda_max")
        if not 0.0 < delta_min <= delta_max:
            raise ValueError("require 0 < delta_min <= delta_max")
        if not 0.0 < gamma_min < gamma_max < 1.0:
            raise ValueError("require 0 < gamma_min < gamma_max < 1")
        if not 0.0 < contraction_floor < 0.01:
            raise ValueError("contraction_floor must be in (0, 0.01)")
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        if not isinstance(debug_checks, bool):
            raise TypeError("debug_checks must be boolean")

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.num_poles = num_poles
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.contraction_floor = float(contraction_floor)
        self.eps = float(eps)
        self.debug_checks = debug_checks

        if num_poles == 1:
            rates = [math.sqrt(self.lambda_min * self.lambda_max)]
        else:
            rates = torch.logspace(
                math.log10(self.lambda_min),
                math.log10(self.lambda_max),
                steps=num_poles,
                dtype=torch.float32,
            ).tolist()
        self.register_buffer("rates", torch.tensor(rates, dtype=torch.float32))
        self.register_buffer("log_rates", torch.log(torch.tensor(rates, dtype=torch.float32)))

        self.input_norm = nn.LayerNorm(model_dim)
        self.query_projection = nn.Linear(model_dim, num_heads * key_dim, bias=False)
        self.key_projection = nn.Linear(model_dim, num_heads * key_dim, bias=False)
        self.value_projection = nn.Linear(model_dim, num_heads * value_dim, bias=False)
        self.delta_projection = nn.Linear(model_dim, 1)
        self.gamma_projection = nn.Linear(model_dim, 1)
        self.beta_projection = nn.Linear(model_dim, num_heads)

        # Start at dt=1, gamma=0.5 and beta=1.0.
        with torch.no_grad():
            self.delta_projection.weight.zero_()
            fraction = (1.0 - self.delta_min) / (self.delta_max - self.delta_min)
            fraction = min(max(fraction, 1e-6), 1.0 - 1e-6)
            self.delta_projection.bias.fill_(math.log(fraction / (1.0 - fraction)))
            self.gamma_projection.weight.zero_()
            self.gamma_projection.bias.zero_()
            self.beta_projection.weight.zero_()
            self.beta_projection.bias.zero_()

        self.output_projection = nn.Linear(num_heads * value_dim, model_dim, bias=False)

    def _safe_unit(self, tensor: Tensor, *, name: str) -> Tensor:
        scale = tensor.abs().amax(dim=-1, keepdim=True)
        if self.debug_checks:
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} contains NaN or Inf")
            if bool((scale <= self.eps).any()):
                raise ValueError(f"{name} contains a zero or near-zero vector")
        scaled = tensor / scale.clamp_min(self.eps)
        norm = torch.linalg.vector_norm(scaled, ord=2, dim=-1, keepdim=True)
        unit = scaled / norm.clamp_min(self.eps)
        fallback = torch.zeros_like(unit)
        fallback[..., 0] = 1.0
        return torch.where(scale <= self.eps, fallback, unit)

    def mixture_weights(self, gamma: Tensor) -> Tensor:
        """Normalized log-grid quadrature weights for lambda^(gamma-1) d lambda.

        Under lambda = exp(z), d lambda = lambda dz, so the log-grid
        quadrature term is proportional to lambda_p ** gamma. The common
        1/Gamma(gamma) and grid-spacing factors cancel after normalization.
        """
        if not isinstance(gamma, Tensor) or not torch.is_floating_point(gamma):
            raise TypeError("gamma must be a floating-point tensor")
        if gamma.device != self.rates.device:
            raise ValueError("gamma and module parameters must share a device")
        log_rates = self.log_rates.to(device=gamma.device, dtype=torch.float32)
        log_weight = gamma.float().unsqueeze(-1) * log_rates
        return torch.softmax(log_weight, dim=-1)

    def forward(
        self,
        hidden: Tensor,
        *,
        initial_state: Optional[Tensor] = None,
        return_state: bool = False,
        valid_mask: Optional[Tensor] = None,
        reset_mask: Optional[Tensor] = None,
    ):
        if not isinstance(hidden, Tensor):
            raise TypeError("hidden must be a torch.Tensor")
        if hidden.ndim != 3 or hidden.shape[-1] != self.model_dim:
            raise ValueError(f"hidden must have shape [batch, time, {self.model_dim}]")
        if not torch.is_floating_point(hidden):
            raise TypeError("hidden must use a floating-point dtype")
        if hidden.device != self.input_norm.weight.device:
            raise ValueError("hidden and module parameters must share a device")

        batch, time, _ = hidden.shape
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (batch, time):
                raise ValueError(f"valid_mask must have shape {(batch, time)}")
            if valid_mask.dtype != torch.bool or valid_mask.device != hidden.device:
                raise TypeError("valid_mask must be boolean and share hidden device")
        if reset_mask is not None:
            if not isinstance(reset_mask, Tensor) or tuple(reset_mask.shape) != (batch, time):
                raise ValueError(f"reset_mask must have shape {(batch, time)}")
            if reset_mask.dtype != torch.bool or reset_mask.device != hidden.device:
                raise TypeError("reset_mask must be boolean and share hidden device")
        expected_state_shape = (
            batch, self.num_poles, self.num_heads, self.value_dim, self.key_dim
        )
        if initial_state is None:
            state = torch.zeros(
                expected_state_shape, device=hidden.device, dtype=torch.float32
            )
        else:
            if not isinstance(initial_state, Tensor):
                raise TypeError("initial_state must be a tensor")
            if tuple(initial_state.shape) != expected_state_shape:
                raise ValueError(f"initial_state shape must be {expected_state_shape}")
            if initial_state.device != hidden.device or not torch.is_floating_point(initial_state):
                raise ValueError("initial_state must be floating point and share hidden device")
            state = initial_state.float()
            if self.debug_checks and not bool(torch.isfinite(state).all()):
                raise ValueError("initial_state contains NaN or Inf")

        normalized = self.input_norm(hidden)
        query = self.query_projection(normalized).reshape(
            batch, time, self.num_heads, self.key_dim
        ).float()
        key = self.key_projection(normalized).reshape(
            batch, time, self.num_heads, self.key_dim
        ).float()
        value = self.value_projection(normalized).reshape(
            batch, time, self.num_heads, self.value_dim
        ).float()
        # Bounded values make the additive state injection auditable.
        value = torch.tanh(value)
        if self.debug_checks and not bool(torch.isfinite(value).all()):
            raise ValueError("value contains NaN or Inf")
        query = self._safe_unit(query, name="query")
        key = self._safe_unit(key, name="key")

        delta = self.delta_min + (
            self.delta_max - self.delta_min
        ) * torch.sigmoid(self.delta_projection(normalized).float().squeeze(-1))
        gamma = self.gamma_min + (
            self.gamma_max - self.gamma_min
        ) * torch.sigmoid(self.gamma_projection(normalized).float().squeeze(-1))
        beta = 2.0 * torch.sigmoid(self.beta_projection(normalized).float())
        mixture = self.mixture_weights(gamma)

        if self.debug_checks:
            for tensor, name in ((delta, "delta"), (gamma, "gamma"), (beta, "beta")):
                if not bool(torch.isfinite(tensor).all()):
                    raise FloatingPointError(f"{name} contains NaN or Inf")

        outputs = []
        rates = self.rates.to(device=hidden.device, dtype=torch.float32)
        for step in range(time):
            if reset_mask is not None:
                reset = reset_mask[:, step, None, None, None, None]
                state = torch.where(reset, torch.zeros_like(state), state)
            key_t = key[:, step]
            query_t = query[:, step]
            value_t = value[:, step]
            delta_t = delta[:, step]

            # torch.exp(-1e-8) rounds to 1 in fp32. Clamp to a representable
            # strict contraction instead of allowing a frozen slowest pole.
            alpha = torch.exp(-delta_t.unsqueeze(-1) * rates.unsqueeze(0))
            alpha = alpha.clamp(max=1.0 - self.contraction_floor)

            projected = torch.einsum("bphvk,bhk->bphv", state, key_t)
            beta_t = beta[:, step]
            correction = (
                beta_t[:, None, :, None, None]
                * projected.unsqueeze(-1)
                * key_t[:, None, :, None, :]
            )
            decayed = alpha[:, :, None, None, None] * (state - correction)
            write = (
                beta_t[:, None, :, None, None]
                * value_t[:, None, :, :, None]
                * key_t[:, None, :, None, :]
            )
            candidate_state = decayed + write
            if valid_mask is None:
                state = candidate_state
            else:
                active = valid_mask[:, step, None, None, None, None]
                state = torch.where(active, candidate_state, state)

            per_pole_read = torch.einsum(
                "bphvk,bhk->bphv", state, query_t
            )
            weights_t = mixture[:, step]
            read = torch.einsum("bp,bphv->bhv", weights_t, per_pole_read)
            outputs.append(read.reshape(batch, self.num_heads * self.value_dim))

        if time:
            memory_output = torch.stack(outputs, dim=1)
        else:
            memory_output = hidden.new_empty(
                batch, 0, self.num_heads * self.value_dim
            ).float()

        result = self.output_projection(memory_output.to(dtype=hidden.dtype))
        return (result, state) if return_state else result
