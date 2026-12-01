# SPDX-License-Identifier: Apache-2.0
"""Differentiable block-Cayley delta memory for Q-Mini-LDL.

This module is an optional PyTorch training component. The dependency is kept
out of qz1's standard-library reference package.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn


class BlockCayleyDeltaMemory(nn.Module):
    """Multi-head, differentiable Cayley-Delta fast memory.

    Inputs:
        query, key: [batch, time, heads, key_dim]
        value:      [batch, time, heads, value_dim]
        initial_state (optional): [batch, heads, value_dim, key_dim]

    Outputs:
        output: [batch, time, heads, value_dim]
        state (if return_state=True): [batch, heads, value_dim, key_dim]

    Each adjacent pair of key channels receives a content-conditioned 2x2
    Cayley rotation. An unmatched final channel (odd key_dim) is left fixed.
    The recurrence is unrolled sequentially over time and remains fully
    differentiable through both inputs and learned parameters.
    """

    def __init__(
        self,
        num_heads: int,
        key_dim: int,
        value_dim: int,
        *,
        alpha_max: float = 0.999,
        alpha_init: float = 0.95,
        omega_max: float = 4.0,
        eps: float = 1e-6,
        debug_checks: bool = False,
    ) -> None:
        super().__init__()
        for value, name in (
            (num_heads, "num_heads"),
            (key_dim, "key_dim"),
            (value_dim, "value_dim"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")
        for value, name in (
            (alpha_max, "alpha_max"),
            (alpha_init, "alpha_init"),
            (omega_max, "omega_max"),
            (eps, "eps"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")

        if not 0.0 < alpha_max < 1.0:
            raise ValueError("alpha_max must be in (0, 1) for a strict decay bound")
        if not 0.0 < alpha_init < alpha_max:
            raise ValueError("alpha_init must be in (0, alpha_max)")
        if omega_max <= 0.0:
            raise ValueError("omega_max must be greater than zero")
        if eps <= 0.0:
            raise ValueError("eps must be greater than zero")

        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.alpha_max = float(alpha_max)
        self.alpha_init = float(alpha_init)
        self.omega_max = float(omega_max)
        self.eps = float(eps)
        self.debug_checks = bool(debug_checks)
        self.num_pairs = key_dim // 2

        # Per-head content-conditioned decay and write gates.
        # alpha = alpha_max * sigmoid(logit_alpha); beta = 2 * sigmoid(logit_beta).
        self.gate_weight = nn.Parameter(torch.zeros(num_heads, 2, key_dim))
        self.gate_bias = nn.Parameter(torch.zeros(num_heads, 2))
        alpha_probability = alpha_init / alpha_max
        alpha_logit = math.log(alpha_probability / (1.0 - alpha_probability))
        with torch.no_grad():
            self.gate_bias[:, 0].fill_(alpha_logit)
            self.gate_bias[:, 1].zero_()  # beta starts at 1.0.

        # Structured skew generator for each 2D channel pair:
        # Omega_j = [[0, omega_j], [-omega_j, 0]].
        # Each pair is conditioned only on its two local key channels.
        self.rotation_weight = nn.Parameter(torch.zeros(num_heads, self.num_pairs, 2))
        self.rotation_bias = nn.Parameter(torch.zeros(num_heads, self.num_pairs))

    def _check_inputs(self, query: Tensor, key: Tensor, value: Tensor) -> None:
        if not all(isinstance(item, Tensor) for item in (query, key, value)):
            raise TypeError("query, key and value must be torch.Tensor instances")
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            raise ValueError("query, key and value must have rank 4: [batch,time,heads,dim]")
        if query.shape != key.shape:
            raise ValueError("query and key must have identical shapes")
        batch, time, heads, key_dim = query.shape
        if heads != self.num_heads or key_dim != self.key_dim:
            raise ValueError(
                f"query/key trailing dimensions must be [{self.num_heads}, {self.key_dim}]"
            )
        if value.shape != (batch, time, self.num_heads, self.value_dim):
            raise ValueError(
                f"value shape must be [{batch}, {time}, {self.num_heads}, {self.value_dim}]"
            )
        if not (torch.is_floating_point(query) and torch.is_floating_point(key)
                and torch.is_floating_point(value)):
            raise TypeError("query, key and value must use floating-point dtypes")
        if query.device != key.device or query.device != value.device:
            raise ValueError("query, key and value must be on the same device")
        if query.dtype != key.dtype or query.dtype != value.dtype:
            raise ValueError("query, key and value must use the same dtype")
        if query.device != self.gate_weight.device:
            raise ValueError("inputs and module parameters must be on the same device")

    def _safe_unit(self, tensor: Tensor, *, name: str) -> Tensor:
        # Scale first to avoid overflow when finite inputs have very large
        # magnitudes. NaN/Inf values are deliberately allowed to propagate
        # unless debug_checks is enabled; they must never be silently mapped
        # onto the zero-vector fallback.
        scale = tensor.abs().amax(dim=-1, keepdim=True)
        if self.debug_checks:
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} contains NaN or Inf")
            if bool((scale <= self.eps).any()):
                raise ValueError(f"{name} contains a zero or near-zero vector")
        scaled = tensor / scale.clamp_min(self.eps)
        scaled_norm = torch.linalg.vector_norm(scaled, ord=2, dim=-1, keepdim=True)
        normalized = scaled / scaled_norm.clamp_min(self.eps)

        # A deterministic unit fallback keeps the recurrence well-defined if a
        # projection collapses exactly to zero. It is a safety fallback, not a
        # learned representation; debug_checks can be enabled to reject it.
        fallback = torch.zeros_like(normalized)
        fallback[..., 0] = 1.0
        return torch.where(scale <= self.eps, fallback, normalized)

    def _rotation_coefficients(self, key: Tensor) -> tuple[Tensor, Tensor]:
        if self.num_pairs == 0:
            empty_shape = (*key.shape[:-1], 0)
            empty = key.new_empty(empty_shape)
            return empty, empty

        local_pairs = key[..., : 2 * self.num_pairs].reshape(
            *key.shape[:-1], self.num_pairs, 2
        )
        weights = self.rotation_weight.to(dtype=key.dtype)
        bias = self.rotation_bias.to(dtype=key.dtype)
        omega_logits = (local_pairs * weights).sum(dim=-1) + bias
        omega = self.omega_max * torch.tanh(omega_logits)

        # Closed-form Cayley transform for a 2x2 skew block. This avoids a
        # dense d_k x d_k inverse/solve and preserves an exact SO(2) block.
        half = 0.5 * omega
        denominator = 1.0 + half.square()
        cosine = (1.0 - half.square()) / denominator
        sine = omega / denominator
        return cosine, sine

    def _rotate_state(self, state: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        if self.num_pairs == 0:
            return state

        even = state[..., : 2 * self.num_pairs : 2]
        odd = state[..., 1 : 2 * self.num_pairs : 2]
        cosine = cosine.unsqueeze(-2)
        sine = sine.unsqueeze(-2)
        rotated_even = even * cosine + odd * sine
        rotated_odd = -even * sine + odd * cosine
        paired = torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)
        if self.key_dim % 2:
            return torch.cat((paired, state[..., -1:]), dim=-1)
        return paired


    def write_exact(
        self,
        key: Tensor,
        value: Tensor,
        *,
        initial_state: Optional[Tensor] = None,
        query: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Write one vector with beta=1 and return readout plus updated state.

        Shapes: key/query [B,H,K], value [B,H,V], state [B,H,V,K].
        The update is the same bounded Cayley transport as forward, followed
        by an exact delta overwrite. In exact arithmetic, updated_state @ k
        equals value (up to floating-point rounding in the tensor dtype).
        """
        if not isinstance(key, Tensor) or not isinstance(value, Tensor):
            raise TypeError("key and value must be tensors")
        if key.ndim != 3 or tuple(key.shape[1:]) != (self.num_heads, self.key_dim):
            raise ValueError(
                f"key must have shape [batch, {self.num_heads}, {self.key_dim}]"
            )
        batch = key.shape[0]
        if tuple(value.shape) != (batch, self.num_heads, self.value_dim):
            raise ValueError(
                f"value must have shape [batch, {self.num_heads}, {self.value_dim}]"
            )
        if not torch.is_floating_point(key) or not torch.is_floating_point(value):
            raise TypeError("key and value must be floating-point tensors")
        if key.device != value.device or key.device != self.gate_weight.device:
            raise ValueError("key, value and memory parameters must share a device")
        if key.dtype != value.dtype:
            raise ValueError("key and value must have the same dtype")

        read_query = key if query is None else query
        if not isinstance(read_query, Tensor) or tuple(read_query.shape) != tuple(key.shape):
            raise ValueError("query must have the same [batch, heads, key_dim] shape as key")
        if read_query.device != key.device or read_query.dtype != key.dtype:
            raise ValueError("query must share key device and dtype")

        work_dtype = (
            torch.float32 if key.dtype in (torch.float16, torch.bfloat16) else key.dtype
        )
        k = self._safe_unit(key.to(dtype=work_dtype), name="key")
        q = self._safe_unit(read_query.to(dtype=work_dtype), name="query")
        v = value.to(dtype=work_dtype)

        expected = (batch, self.num_heads, self.value_dim, self.key_dim)
        if initial_state is None:
            state = torch.zeros(expected, device=key.device, dtype=work_dtype)
        else:
            if not isinstance(initial_state, Tensor):
                raise TypeError("initial_state must be a tensor")
            if tuple(initial_state.shape) != expected:
                raise ValueError(f"initial_state shape must be {expected}")
            if initial_state.device != key.device or not torch.is_floating_point(initial_state):
                raise ValueError("initial_state must be floating point and share key device")
            state = initial_state.to(dtype=work_dtype)

        if self.debug_checks:
            if (
                not bool(torch.isfinite(v).all())
                or not bool(torch.isfinite(state).all())
            ):
                raise ValueError("value or initial_state contains NaN or Inf")

        cosine, sine = self._rotation_coefficients(k.unsqueeze(1))
        transported = self._rotate_state(state, cosine[:, 0], sine[:, 0])
        projected = (transported * k.unsqueeze(-2)).sum(dim=-1)
        alpha_logits = (
            torch.einsum(
                "bhk,hk->bh", k, self.gate_weight[:, 0].to(dtype=work_dtype)
            )
            + self.gate_bias[:, 0].to(dtype=work_dtype)
        )
        alpha = self.alpha_max * torch.sigmoid(alpha_logits)
        updated = (
            alpha[..., None, None]
            * (transported - projected.unsqueeze(-1) * k.unsqueeze(-2))
            + v.unsqueeze(-1) * k.unsqueeze(-2)
        )
        read = (updated * q.unsqueeze(-2)).sum(dim=-1)
        return read.to(dtype=key.dtype), updated


    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        initial_state: Optional[Tensor] = None,
        return_state: bool = False,
        valid_mask: Optional[Tensor] = None,
        reset_mask: Optional[Tensor] = None,
        alpha_override: Optional[Tensor] = None,
        beta_override: Optional[Tensor] = None,
        alpha_scale: Optional[Tensor] = None,
        beta_shift: Optional[Tensor] = None,
    ):
        """Process a sequence causally with learned and optional gain-modulated gates.

        alpha_override/beta_override replace learned gates. Alternatively,
        alpha_scale multiplies learned alpha and beta_shift is added to learned
        beta before it is clamped to [0, 2].
        """
        self._check_inputs(query, key, value)
        batch, time, _, _ = query.shape
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (batch, time):
                raise ValueError(f"valid_mask must have shape {(batch, time)}")
            if valid_mask.dtype != torch.bool or valid_mask.device != query.device:
                raise TypeError("valid_mask must be boolean and share the input device")
        if reset_mask is not None:
            if not isinstance(reset_mask, Tensor) or tuple(reset_mask.shape) != (batch, time):
                raise ValueError(f"reset_mask must have shape {(batch, time)}")
            if reset_mask.dtype != torch.bool or reset_mask.device != query.device:
                raise TypeError("reset_mask must be boolean and share the input device")
        if (alpha_override is None) != (beta_override is None):
            raise ValueError("alpha_override and beta_override must be supplied together")
        if (alpha_scale is None) != (beta_shift is None):
            raise ValueError("alpha_scale and beta_shift must be supplied together")
        if alpha_override is not None and alpha_scale is not None:
            raise ValueError("gate overrides cannot be combined with gate modulation")

        # Keep memory accumulation in fp32 for fp16/bf16 inputs. Float64 is
        # retained for gradcheck and high-precision reference comparisons.
        work_dtype = (
            torch.float32
            if query.dtype in (torch.float16, torch.bfloat16)
            else query.dtype
        )
        q = self._safe_unit(query.to(dtype=work_dtype), name="query")
        k = self._safe_unit(key.to(dtype=work_dtype), name="key")
        v = value.to(dtype=work_dtype)

        if initial_state is None:
            state = torch.zeros(
                batch,
                self.num_heads,
                self.value_dim,
                self.key_dim,
                device=query.device,
                dtype=work_dtype,
            )
        else:
            if not isinstance(initial_state, Tensor):
                raise TypeError("initial_state must be a torch.Tensor")
            expected = (batch, self.num_heads, self.value_dim, self.key_dim)
            if tuple(initial_state.shape) != expected:
                raise ValueError(f"initial_state shape must be {expected}")
            if initial_state.device != query.device:
                raise ValueError("initial_state must be on the same device as inputs")
            if not torch.is_floating_point(initial_state):
                raise TypeError("initial_state must use a floating-point dtype")
            state = initial_state.to(dtype=work_dtype)

        if self.debug_checks:
            if not bool(torch.isfinite(v).all()):
                raise ValueError("value contains NaN or Inf")
            if not bool(torch.isfinite(state).all()):
                raise ValueError("initial_state contains NaN or Inf")

        if time == 0:
            output = torch.empty(
                batch, 0, self.num_heads, self.value_dim,
                device=query.device, dtype=work_dtype
            )
            output = output.to(dtype=query.dtype)
            return (output, state) if return_state else output

        expected_gates = (batch, time, self.num_heads)
        if alpha_override is not None:
            for gate, name in ((alpha_override, "alpha_override"), (beta_override, "beta_override")):
                if not isinstance(gate, Tensor) or tuple(gate.shape) != expected_gates:
                    raise ValueError(f"{name} must have shape {expected_gates}")
                if gate.device != query.device or not torch.is_floating_point(gate):
                    raise ValueError(f"{name} must be floating point and share the input device")
                if not bool(torch.isfinite(gate).all()):
                    raise ValueError(f"{name} contains NaN or Inf")
            alpha = alpha_override.to(dtype=work_dtype)
            beta = beta_override.to(dtype=work_dtype)
            if not bool(((alpha >= 0.0) & (alpha <= self.alpha_max)).all()):
                raise ValueError("alpha_override must be in [0, alpha_max]")
            if not bool(((beta >= 0.0) & (beta <= 2.0)).all()):
                raise ValueError("beta_override must be in [0, 2]")
        else:
            gate_weight = self.gate_weight.to(dtype=work_dtype)
            gate_bias = self.gate_bias.to(dtype=work_dtype)
            gate_logits = torch.einsum("bthk,hck->bthc", k, gate_weight) + gate_bias
            alpha = self.alpha_max * torch.sigmoid(gate_logits[..., 0])
            beta = 2.0 * torch.sigmoid(gate_logits[..., 1])
            if alpha_scale is not None:
                for gate, name in ((alpha_scale, "alpha_scale"), (beta_shift, "beta_shift")):
                    if not isinstance(gate, Tensor) or tuple(gate.shape) != expected_gates:
                        raise ValueError(f"{name} must have shape {expected_gates}")
                    if gate.device != query.device or not torch.is_floating_point(gate):
                        raise ValueError(f"{name} must be floating point and share the input device")
                    if not bool(torch.isfinite(gate).all()):
                        raise ValueError(f"{name} contains NaN or Inf")
                alpha_scale_work = alpha_scale.to(dtype=work_dtype)
                beta_shift_work = beta_shift.to(dtype=work_dtype)
                if not bool(((alpha_scale_work >= 0.0) & (alpha_scale_work <= 1.0)).all()):
                    raise ValueError("alpha_scale must be in [0, 1]")
                if not bool(((beta_shift_work >= -1.0) & (beta_shift_work <= 1.0)).all()):
                    raise ValueError("beta_shift must be in [-1, 1]")
                alpha = alpha * alpha_scale_work
                beta = (beta + beta_shift_work).clamp(min=0.0, max=2.0)
        cosine, sine = self._rotation_coefficients(k)

        outputs = []
        for step in range(time):
            if reset_mask is not None:
                reset = reset_mask[:, step, None, None, None]
                state = torch.where(reset, torch.zeros_like(state), state)
            transported = self._rotate_state(state, cosine[:, step], sine[:, step])
            key_t = k[:, step]       # [B, H, K]
            query_t = q[:, step]     # [B, H, K]
            value_t = v[:, step]     # [B, H, V]
            alpha_t = alpha[:, step] # [B, H]
            beta_t = beta[:, step]   # [B, H]

            projected = (transported * key_t.unsqueeze(-2)).sum(dim=-1)
            candidate_state = (
                alpha_t[..., None, None]
                * (
                    transported
                    - beta_t[..., None, None]
                    * projected.unsqueeze(-1)
                    * key_t.unsqueeze(-2)
                )
                + beta_t[..., None, None]
                * value_t.unsqueeze(-1)
                * key_t.unsqueeze(-2)
            )
            if valid_mask is None:
                state = candidate_state
            else:
                active = valid_mask[:, step, None, None, None]
                state = torch.where(active, candidate_state, state)
            read = (state * query_t.unsqueeze(-2)).sum(dim=-1)
            outputs.append(read)

        output = torch.stack(outputs, dim=1).to(dtype=query.dtype)
        return (output, state) if return_state else output
