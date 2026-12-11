# SPDX-License-Identifier: Apache-2.0
"""Integrated attention-free multi-bank Delta memory reference for QZ1 V2.

The implementation is deliberately sequential over time. Routing is
per-example and per-head; there is no cross-batch load-balancing term.
Only selected banks are decayed and written. The state has fixed shape for a
fixed configuration and is returned separately from token outputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .dual_clock import DualClockConfig, DualClockRetention
from .plane_rotation import apply_rank2_plane_rotation
from .signed_power import signed_power_readout


@dataclass(frozen=True)
class ZAME6Config:
    num_heads: int = 4
    key_dim: int = 32
    value_dim: int = 32
    num_banks: int = 16
    active_banks: int = 2
    beta_init: float = 1.0
    alpha_default: float = 0.95
    value_norm_limit: float = 10.0
    eps: float = 1e-6
    enable_dual_clock: bool = True
    anchor_fraction: float = 0.25
    anchor_retention: float = 0.9999
    num_decay_poles: int = 4
    tau_min: float = 8.0
    tau_max: float = 4096.0
    enable_plane_rotation: bool = False
    enable_signed_power: bool = False
    signed_power_exponent: float = 2.0

    def __post_init__(self) -> None:
        for value, name in (
            (self.num_heads, "num_heads"),
            (self.key_dim, "key_dim"),
            (self.value_dim, "value_dim"),
            (self.num_banks, "num_banks"),
            (self.active_banks, "active_banks"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.key_dim < 2:
            raise ValueError("key_dim must be at least 2")
        if self.active_banks > self.num_banks:
            raise ValueError("active_banks cannot exceed num_banks")
        for value, name in (
            (self.beta_init, "beta_init"),
            (self.alpha_default, "alpha_default"),
            (self.value_norm_limit, "value_norm_limit"),
            (self.eps, "eps"),
            (self.signed_power_exponent, "signed_power_exponent"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 < self.beta_init < 2.0:
            raise ValueError("beta_init must be in (0, 2)")
        if not 0.0 <= self.alpha_default <= 1.0:
            raise ValueError("alpha_default must be in [0, 1]")
        if self.value_norm_limit <= 0.0 or self.eps <= 0.0:
            raise ValueError("value_norm_limit and eps must be positive")
        if self.signed_power_exponent < 1.0:
            raise ValueError("signed_power_exponent must be at least 1.0")
        for flag, name in (
            (self.enable_dual_clock, "enable_dual_clock"),
            (self.enable_plane_rotation, "enable_plane_rotation"),
            (self.enable_signed_power, "enable_signed_power"),
        ):
            if not isinstance(flag, bool):
                raise TypeError(f"{name} must be a bool")
        if self.enable_dual_clock:
            dual = DualClockConfig(
                anchor_fraction=self.anchor_fraction,
                anchor_retention=self.anchor_retention,
                num_decay_poles=self.num_decay_poles,
                tau_min=self.tau_min,
                tau_max=self.tau_max,
            )
            DualClockRetention(dual).channel_layout(self.value_dim)


@dataclass(frozen=True)
class ZAME6State:
    """Caller-owned fixed-size recurrent memory state."""

    memory: Tensor
    write_counts: Tensor

    def detach(self) -> "ZAME6State":
        return ZAME6State(self.memory.detach(), self.write_counts.detach())

    def to(
        self,
        device: torch.device | str,
        dtype: Optional[torch.dtype] = None,
    ) -> "ZAME6State":
        target_dtype = self.memory.dtype if dtype is None else dtype
        return ZAME6State(
            self.memory.to(device=device, dtype=target_dtype),
            self.write_counts.to(device=device),
        )


class ZAME6(nn.Module):
    """Top-k multi-bank Delta memory with explicit optional ablations.

    Step input shapes:
      query/key: [B,H,key_dim]
      value:     [B,H,value_dim]
      state.memory: [B,H,M,value_dim,key_dim]

    Rotation override is a tuple (u, v, theta), broadcastable to [B,H,*].
    Beta may be a scalar or a tensor broadcastable to [B,H]. When omitted,
    a learned head-specific beta in (0,2) is used.
    """

    def __init__(self, config: Optional[ZAME6Config] = None) -> None:
        super().__init__()
        self.config = ZAME6Config() if config is None else config
        if not isinstance(self.config, ZAME6Config):
            raise TypeError("config must be a ZAME6Config")
        c = self.config
        self.router = nn.Linear(2 * c.key_dim, c.num_banks, bias=True)
        initial_probability = c.beta_init / 2.0
        beta_logit = math.log(initial_probability / (1.0 - initial_probability))
        self.beta_logits = nn.Parameter(torch.full((c.num_heads,), beta_logit))

        if c.enable_dual_clock:
            self.dual_clock = DualClockRetention(DualClockConfig(
                anchor_fraction=c.anchor_fraction,
                anchor_retention=c.anchor_retention,
                num_decay_poles=c.num_decay_poles,
                tau_min=c.tau_min,
                tau_max=c.tau_max,
            ))
        else:
            self.dual_clock = None

        if c.enable_plane_rotation:
            vectors = torch.zeros(c.num_heads, 2, c.key_dim)
            vectors[:, 0, 0] = 1.0
            vectors[:, 1, 1] = 1.0
            self.rotation_vectors = nn.Parameter(vectors)
            self.rotation_angles = nn.Parameter(torch.zeros(c.num_heads))
        else:
            self.register_parameter("rotation_vectors", None)
            self.register_parameter("rotation_angles", None)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: Optional[torch.dtype] = None,
    ) -> ZAME6State:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        actual_dtype = torch.float32 if dtype is None else dtype
        if actual_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("state dtype must be floating point")
        c = self.config
        target = torch.device(device)
        memory = torch.zeros(
            batch_size, c.num_heads, c.num_banks, c.value_dim, c.key_dim,
            device=target, dtype=actual_dtype,
        )
        counts = torch.zeros(
            batch_size, c.num_heads, c.num_banks, device=target, dtype=torch.long
        )
        return ZAME6State(memory, counts)

    def _validate_state(self, state: ZAME6State, batch: int, device, dtype) -> None:
        if not isinstance(state, ZAME6State):
            raise TypeError("state must be a ZAME6State")
        c = self.config
        expected_memory = (batch, c.num_heads, c.num_banks, c.value_dim, c.key_dim)
        expected_counts = (batch, c.num_heads, c.num_banks)
        if not isinstance(state.memory, Tensor) or tuple(state.memory.shape) != expected_memory:
            raise ValueError(f"state.memory must have shape {expected_memory}")
        if not torch.is_floating_point(state.memory):
            raise TypeError("state.memory must be floating point")
        if state.memory.device != device or state.memory.dtype != dtype:
            raise ValueError("state.memory must share input device and dtype")
        if not bool(torch.isfinite(state.memory).all()):
            raise ValueError("state.memory contains NaN or Inf")
        if not isinstance(state.write_counts, Tensor) or tuple(state.write_counts.shape) != expected_counts:
            raise ValueError(f"state.write_counts must have shape {expected_counts}")
        if state.write_counts.dtype != torch.long or state.write_counts.device != device:
            raise TypeError("state.write_counts must be int64 on the input device")
        if bool((state.write_counts < 0).any()):
            raise ValueError("state.write_counts cannot be negative")

    def _normalize(self, vectors: Tensor, *, name: str) -> Tensor:
        if not bool(torch.isfinite(vectors).all()):
            raise ValueError(f"{name} contains NaN or Inf")
        scale = vectors.abs().amax(dim=-1, keepdim=True)
        if bool((scale <= self.config.eps).any()):
            raise ValueError(f"{name} contains a zero or near-zero vector")
        scaled = vectors / scale
        norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
        return scaled / norm.clamp_min(self.config.eps)

    def _beta_tensor(self, beta, batch: int, device, dtype) -> Tensor:
        if beta is None:
            beta_value = 2.0 * torch.sigmoid(self.beta_logits.to(device=device, dtype=dtype))
        elif isinstance(beta, Tensor):
            if beta.device != device or not torch.is_floating_point(beta):
                raise TypeError("beta tensor must be floating point and share input device")
            beta_value = beta.to(dtype=dtype)
        elif isinstance(beta, (int, float)) and not isinstance(beta, bool):
            beta_value = torch.tensor(beta, device=device, dtype=dtype)
        else:
            raise TypeError("beta must be None, a real scalar or a floating tensor")
        if not bool(torch.isfinite(beta_value).all()):
            raise ValueError("beta contains NaN or Inf")
        try:
            beta_value = torch.broadcast_to(beta_value, (batch, self.config.num_heads))
        except RuntimeError as exc:
            raise ValueError("beta must be broadcastable to [batch, num_heads]") from exc
        if bool(((beta_value < 0.0) | (beta_value > 2.0)).any()):
            raise ValueError("beta must be in [0, 2]")
        return beta_value

    def _rotation(self, rotation, query: Tensor):
        c = self.config
        if rotation is None:
            if not c.enable_plane_rotation:
                return None
            u = self.rotation_vectors[:, 0].to(dtype=query.dtype)
            v = self.rotation_vectors[:, 1].to(dtype=query.dtype)
            theta = self.rotation_angles.to(dtype=query.dtype)
        else:
            if not isinstance(rotation, tuple) or len(rotation) != 3:
                raise TypeError("rotation must be a tuple (u, v, theta)")
            u, v, theta = rotation
        if not all(isinstance(item, Tensor) for item in (u, v, theta)):
            raise TypeError("rotation u, v and theta must be tensors")
        return (
            u.to(device=query.device, dtype=query.dtype).view(1, c.num_heads, 1, c.key_dim)
            if tuple(u.shape) == (c.num_heads, c.key_dim) else u,
            v.to(device=query.device, dtype=query.dtype).view(1, c.num_heads, 1, c.key_dim)
            if tuple(v.shape) == (c.num_heads, c.key_dim) else v,
            theta.to(device=query.device, dtype=query.dtype).view(1, c.num_heads, 1)
            if tuple(theta.shape) == (c.num_heads,) else theta,
        )

    def forward_step(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        state: Optional[ZAME6State] = None,
        *,
        beta=None,
        reset_mask: Optional[Tensor] = None,
        rotation=None,
        return_aux: bool = False,
        target_value: Optional[Tensor] = None,
    ):
        c = self.config
        expected_query = (query.shape[0], c.num_heads, c.key_dim) if isinstance(query, Tensor) and query.ndim == 3 else None
        if not isinstance(query, Tensor) or tuple(query.shape) != expected_query:
            raise ValueError(f"query must have shape [batch, {c.num_heads}, {c.key_dim}]")
        batch = query.shape[0]
        if batch <= 0:
            raise ValueError("batch must be positive")
        if not isinstance(key, Tensor) or tuple(key.shape) != tuple(query.shape):
            raise ValueError("key must match query shape")
        if not isinstance(value, Tensor) or tuple(value.shape) != (batch, c.num_heads, c.value_dim):
            raise ValueError(f"value must have shape [batch, {c.num_heads}, {c.value_dim}]")
        if not (torch.is_floating_point(query) and torch.is_floating_point(key) and torch.is_floating_point(value)):
            raise TypeError("query, key and value must be floating point")
        if query.device != key.device or query.device != value.device:
            raise ValueError("query, key and value must share a device")
        if query.dtype != key.dtype or query.dtype != value.dtype:
            raise TypeError("query, key and value must share one dtype")
        if query.device != self.router.weight.device:
            raise ValueError("inputs and model parameters must share a device")
        if not bool(torch.isfinite(value).all()):
            raise ValueError("value contains NaN or Inf")
        if bool((value.abs() > c.value_norm_limit).any()):
            raise ValueError("value exceeds configured value_norm_limit")

        query_unit = self._normalize(query, name="query")
        key_unit = self._normalize(key, name="key")
        if state is None:
            state = self.init_state(batch, query.device, query.dtype)
        self._validate_state(state, batch, query.device, query.dtype)
        if reset_mask is not None:
            if not isinstance(reset_mask, Tensor) or reset_mask.dtype != torch.bool:
                raise TypeError("reset_mask must be a boolean [batch] tensor")
            if tuple(reset_mask.shape) != (batch,):
                raise ValueError("reset_mask must have shape [batch]")
            if reset_mask.device != query.device:
                raise ValueError("reset_mask and inputs must share a device")
            state = ZAME6State(
                memory=torch.where(
                    reset_mask.view(batch, 1, 1, 1, 1),
                    torch.zeros_like(state.memory),
                    state.memory,
                ),
                write_counts=torch.where(
                    reset_mask.view(batch, 1, 1),
                    torch.zeros_like(state.write_counts),
                    state.write_counts,
                ),
            )
        beta_tensor = self._beta_tensor(beta, batch, query.device, query.dtype)

        route_features = torch.cat((query_unit, key_unit), dim=-1)
        logits = F.linear(
            route_features.to(dtype=self.router.weight.dtype),
            self.router.weight,
            self.router.bias,
        ).to(dtype=query.dtype)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("router logits contain NaN or Inf")
        bank_ids = torch.argsort(logits, dim=-1, descending=True, stable=True)[
            :, :, :c.active_banks
        ]
        selected_logits = logits.gather(dim=-1, index=bank_ids)
        route_weights = torch.softmax(selected_logits, dim=-1)

        gather_index = bank_ids.unsqueeze(-1).unsqueeze(-1).expand(
            batch, c.num_heads, c.active_banks, c.value_dim, c.key_dim
        )
        selected = state.memory.gather(dim=2, index=gather_index)

        rotation_args = self._rotation(rotation, query)
        if rotation_args is not None:
            selected = apply_rank2_plane_rotation(
                selected, rotation_args[0], rotation_args[1], rotation_args[2],
                eps=c.eps,
            )

        if self.dual_clock is not None:
            retention = self.dual_clock.retention_vector(
                c.value_dim, device=query.device, dtype=query.dtype
            ).view(1, 1, 1, c.value_dim, 1)
        else:
            retention = torch.full(
                (1, 1, 1, c.value_dim, 1), c.alpha_default,
                device=query.device, dtype=query.dtype,
            )
        decayed = selected * retention

        projected = torch.einsum("bhavk,bhk->bhav", decayed, key_unit)
        innovation = value.unsqueeze(2).unsqueeze(-1) - projected.unsqueeze(-1)
        beta_expanded = beta_tensor.view(batch, c.num_heads, 1, 1, 1)
        updated = (
            decayed
            + beta_expanded
            * innovation
            * key_unit.unsqueeze(2).unsqueeze(-2)
        )
        if not bool(torch.isfinite(updated).all()):
            raise FloatingPointError("ZAME6 Delta update produced a non-finite state")

        next_memory = state.memory.scatter(dim=2, index=gather_index, src=updated)
        write_increment = F.one_hot(bank_ids, num_classes=c.num_banks).sum(dim=2)
        next_state = ZAME6State(
            memory=next_memory,
            write_counts=state.write_counts + write_increment,
        )

        read_selected = torch.einsum("bhavk,bhk->bhav", updated, query_unit)
        read = (
            read_selected * route_weights.unsqueeze(-1).unsqueeze(-1)
        ).sum(dim=2)
        if c.enable_signed_power:
            read = signed_power_readout(read, power=c.signed_power_exponent)

        output = read
        if return_aux:
            norms = torch.linalg.vector_norm(
                next_memory.float(), dim=(-2, -1)
            )
            diagnostics = {
                "selected_bank_ids": bank_ids,
                "route_weights": route_weights,
                "write_counts": next_state.write_counts,
                "mean_state_norm": norms.mean(),
                "max_state_norm": norms.max(),
                "query_norm": torch.linalg.vector_norm(query.float(), dim=-1),
                "key_norm": torch.linalg.vector_norm(key.float(), dim=-1),
                "beta": beta_tensor,
                "channel_retention": retention.reshape(c.value_dim),
            }
            if target_value is not None:
                if not isinstance(target_value, Tensor) or tuple(target_value.shape) != tuple(value.shape):
                    raise ValueError("target_value must match value shape")
                if target_value.device != value.device or not torch.is_floating_point(target_value):
                    raise TypeError("target_value must be floating point on the input device")
                if not bool(torch.isfinite(target_value).all()):
                    raise ValueError("target_value contains NaN or Inf")
                diagnostics["memory_read_mse"] = (output - target_value).square().mean()
            return output, next_state, diagnostics
        return output, next_state

    def forward_sequence(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        state: Optional[ZAME6State] = None,
        *,
        beta=None,
        rotation=None,
        reset_mask: Optional[Tensor] = None,
        return_aux: bool = False,
        return_last_only: bool = False,
    ):
        c = self.config
        if not isinstance(query, Tensor) or query.ndim != 4 or query.shape[2:] != (c.num_heads, c.key_dim):
            raise ValueError(f"query must have shape [batch, time, {c.num_heads}, {c.key_dim}]")
        batch, time = query.shape[:2]
        if reset_mask is not None:
            if not isinstance(reset_mask, Tensor) or reset_mask.dtype != torch.bool:
                raise TypeError("reset_mask must be a boolean tensor")
            if tuple(reset_mask.shape) != (batch, time):
                raise ValueError("reset_mask must have shape [batch, time]")
            if reset_mask.device != query.device:
                raise ValueError("reset_mask and inputs must share a device")
        if not isinstance(key, Tensor) or tuple(key.shape) != tuple(query.shape):
            raise ValueError("key must match query shape")
        if not isinstance(value, Tensor) or tuple(value.shape) != (batch, time, c.num_heads, c.value_dim):
            raise ValueError("value must have shape [batch, time, num_heads, value_dim]")
        if time == 0:
            if return_last_only:
                raise ValueError("return_last_only requires a non-empty sequence")
            if state is None:
                state = self.init_state(batch, query.device, query.dtype)
            self._validate_state(state, batch, query.device, query.dtype)
            empty = query.new_empty((batch, 0, c.num_heads, c.value_dim))
            if return_aux:
                return empty, state, []
            return empty, state

        outputs = []
        aux_rows = []
        current_state = state
        for index in range(time):
            step_beta = beta
            if isinstance(beta, Tensor) and tuple(beta.shape) == (batch, time, c.num_heads):
                step_beta = beta[:, index]
            result = self.forward_step(
                query[:, index], key[:, index], value[:, index], current_state,
                beta=step_beta,
                reset_mask=None if reset_mask is None else reset_mask[:, index],
                rotation=rotation,
                return_aux=return_aux,
            )
            if return_aux:
                output_t, current_state, aux = result
                aux_rows.append(aux)
            else:
                output_t, current_state = result
            if not return_last_only:
                outputs.append(output_t)
            else:
                last_output = output_t

        output = last_output if return_last_only else torch.stack(outputs, dim=1)
        if return_aux:
            return output, current_state, aux_rows
        return output, current_state


__all__ = ["ZAME6Config", "ZAME6State", "ZAME6"]
