# SPDX-License-Identifier: Apache-2.0
"""Fixed-capacity exact-online Hopfield-style associative cache.

This is a bounded episodic lookup cache, not an unlimited KV cache and not a
replacement for recurrent language-model memory. Capacity and state bytes are
fixed for a fixed batch/configuration, independent of processed sequence length.
Reads and writes are functional: input state is never mutated in place.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class HopfieldCacheState:
    """Per-stream fixed-size cache state."""

    keys: Tensor
    values: Tensor
    valid: Tensor
    last_access_step: Tensor

    def detach(self) -> "HopfieldCacheState":
        return HopfieldCacheState(
            keys=self.keys.detach(),
            values=self.values.detach(),
            valid=self.valid.detach(),
            last_access_step=self.last_access_step.detach(),
        )

    def to(
        self,
        device: torch.device | str,
        dtype: Optional[torch.dtype] = None,
    ) -> "HopfieldCacheState":
        target_dtype = self.keys.dtype if dtype is None else dtype
        return HopfieldCacheState(
            keys=self.keys.to(device=device, dtype=target_dtype),
            values=self.values.to(device=device, dtype=target_dtype),
            valid=self.valid.to(device=device),
            last_access_step=self.last_access_step.to(device=device),
        )


class HopfieldCache:
    """Sparsemax associative retrieval with deterministic LRU replacement.

    read returns (value, weights, next_state, diagnostics). Supply a
    non-negative step to update last-access metadata for slots receiving
    non-zero Sparsemax weight. Without a step, read is observational.

    write returns (next_state, diagnostics). Existing matching keys are
    overwritten first; new keys use the lowest empty slot; a full cache evicts
    the least-recently-accessed slot, breaking ties by lowest slot index.
    """

    def __init__(
        self,
        *,
        capacity: int = 64,
        key_dim: int,
        value_dim: int,
        temperature: float = 0.1,
        match_threshold: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        for value, name in (
            (capacity, "capacity"),
            (key_dim, "key_dim"),
            (value_dim, "value_dim"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        for value, name in (
            (temperature, "temperature"),
            (match_threshold, "match_threshold"),
            (eps, "eps"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if not 0.0 < match_threshold <= 1.0:
            raise ValueError("match_threshold must be in (0, 1]")
        if eps <= 0.0:
            raise ValueError("eps must be positive")

        self.capacity = capacity
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.temperature = float(temperature)
        self.match_threshold = float(match_threshold)
        self.eps = float(eps)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: Optional[torch.dtype] = None,
    ) -> HopfieldCacheState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        actual_dtype = torch.float32 if dtype is None else dtype
        if actual_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("cache dtype must be float16, bfloat16, float32 or float64")
        target_device = torch.device(device)
        return HopfieldCacheState(
            keys=torch.zeros(batch_size, self.capacity, self.key_dim,
                             device=target_device, dtype=actual_dtype),
            values=torch.zeros(batch_size, self.capacity, self.value_dim,
                               device=target_device, dtype=actual_dtype),
            valid=torch.zeros(batch_size, self.capacity,
                              device=target_device, dtype=torch.bool),
            last_access_step=torch.full(
                (batch_size, self.capacity), -1,
                device=target_device, dtype=torch.long,
            ),
        )

    @staticmethod
    def _check_step(step: Optional[int]) -> Optional[int]:
        if step is None:
            return None
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        return step

    def _validate_state(self, state: HopfieldCacheState) -> int:
        if not isinstance(state, HopfieldCacheState):
            raise TypeError("state must be a HopfieldCacheState")
        for name in ("keys", "values", "valid", "last_access_step"):
            if not isinstance(getattr(state, name, None), Tensor):
                raise TypeError(f"state.{name} must be a tensor")
        if state.keys.ndim != 3 or tuple(state.keys.shape[1:]) != (self.capacity, self.key_dim):
            raise ValueError(f"state.keys must have shape [batch, {self.capacity}, {self.key_dim}]")
        batch = state.keys.shape[0]
        if batch <= 0:
            raise ValueError("state batch cannot be empty")
        if tuple(state.values.shape) != (batch, self.capacity, self.value_dim):
            raise ValueError("state.values has an invalid shape")
        if tuple(state.valid.shape) != (batch, self.capacity) or state.valid.dtype != torch.bool:
            raise ValueError("state.valid must be boolean [batch, capacity]")
        if (
            tuple(state.last_access_step.shape) != (batch, self.capacity)
            or state.last_access_step.dtype != torch.long
        ):
            raise ValueError("state.last_access_step must be int64 [batch, capacity]")
        if not torch.is_floating_point(state.keys) or not torch.is_floating_point(state.values):
            raise TypeError("cache keys and values must be floating point")
        if state.keys.dtype != state.values.dtype:
            raise TypeError("cache keys and values must use the same dtype")
        if any(t.device != state.keys.device for t in (
            state.values, state.valid, state.last_access_step
        )):
            raise ValueError("all cache state tensors must share a device")
        if not bool(torch.isfinite(state.keys).all() and torch.isfinite(state.values).all()):
            raise ValueError("cache state contains NaN or Inf")
        if bool((state.last_access_step[state.valid] < 0).any()):
            raise ValueError("valid cache slots must have a non-negative access step")
        if bool((state.last_access_step[~state.valid] != -1).any()):
            raise ValueError("invalid cache slots must use last_access_step=-1")
        valid_keys = state.keys[state.valid].float()
        if valid_keys.numel() > 0:
            key_norms = torch.linalg.vector_norm(valid_keys, dim=-1)
            if not bool(torch.isclose(key_norms, torch.ones_like(key_norms), atol=1e-3, rtol=1e-3).all()):
                raise ValueError("valid cache keys must be unit-normalized")
        return batch

    def _normalize(self, vectors: Tensor, *, name: str) -> Tensor:
        if not torch.is_floating_point(vectors):
            raise TypeError(f"{name} must be floating point")
        if not bool(torch.isfinite(vectors).all()):
            raise ValueError(f"{name} contains NaN or Inf")
        norms = torch.linalg.vector_norm(vectors.float(), dim=-1, keepdim=True)
        if bool((norms <= self.eps).any()):
            raise ValueError(f"{name} contains a zero or near-zero vector")
        return F.normalize(vectors.to(dtype=torch.float32), dim=-1, eps=self.eps).to(
            dtype=vectors.dtype
        )

    @staticmethod
    def _sparsemax(logits: Tensor) -> Tensor:
        """Numerically stable sparsemax over one non-empty vector."""
        if logits.ndim != 1 or logits.numel() == 0:
            raise ValueError("sparsemax expects one non-empty vector")
        shifted = logits.float() - logits.float().max()
        sorted_logits = torch.sort(shifted, descending=True).values
        cumulative = torch.cumsum(sorted_logits, dim=0)
        ranks = torch.arange(
            1, logits.numel() + 1, device=logits.device, dtype=torch.float32
        )
        support = 1.0 + ranks * sorted_logits > cumulative
        support_size = int(support.sum().item())
        if support_size <= 0:
            raise FloatingPointError("sparsemax found an empty support")
        threshold = (cumulative[support_size - 1] - 1.0) / float(support_size)
        return torch.clamp(shifted - threshold, min=0.0).to(dtype=logits.dtype)

    def _validate_monotonic_step(
        self, step: int, state: HopfieldCacheState
    ) -> None:
        last = state.last_access_step[state.valid]
        if last.numel() > 0 and step < int(last.max().item()):
            raise ValueError("cache access step cannot move backwards")

    def read(
        self,
        query: Tensor,
        state: HopfieldCacheState,
        *,
        step: Optional[int] = None,
    ) -> tuple[Tensor, Tensor, HopfieldCacheState, dict[str, Tensor]]:
        """Read sparse associative values and optionally update LRU metadata."""
        batch = self._validate_state(state)
        self._check_step(step)
        if step is not None:
            self._validate_monotonic_step(step, state)
        if not isinstance(query, Tensor) or tuple(query.shape) != (batch, self.key_dim):
            raise ValueError(f"query must have shape [batch, {self.key_dim}]")
        if not torch.is_floating_point(query):
            raise TypeError("query must be floating point")
        if query.device != state.keys.device:
            raise ValueError("query and cache state must share a device")
        query = self._normalize(query.to(dtype=state.keys.dtype), name="query")
        similarities = torch.einsum("bcd,bd->bc", state.keys, query).float()
        output_rows = []
        weight_rows = []
        access_rows = []
        active_counts = []
        max_similarities = []
        retrieval_valid = []

        for batch_index in range(batch):
            valid_indices = torch.nonzero(
                state.valid[batch_index], as_tuple=False
            ).flatten()
            row_weights = torch.zeros(
                self.capacity, device=state.keys.device, dtype=torch.float32
            )
            if valid_indices.numel() == 0:
                row_output = torch.zeros(
                    self.value_dim, device=state.values.device, dtype=state.values.dtype
                )
                max_similarity = similarities.new_tensor(0.0)
                active_count = torch.zeros((), device=state.keys.device, dtype=torch.long)
                is_valid = torch.zeros((), device=state.keys.device, dtype=torch.bool)
            else:
                valid_scores = similarities[batch_index].index_select(0, valid_indices)
                probabilities = self._sparsemax(valid_scores / self.temperature)
                row_weights = row_weights.index_copy(0, valid_indices, probabilities)
                row_output = torch.sum(
                    state.values[batch_index].float()
                    * row_weights.unsqueeze(-1),
                    dim=0,
                ).to(dtype=state.values.dtype)
                max_similarity = valid_scores.max()
                active_count = (probabilities > 0).sum()
                is_valid = torch.ones((), device=state.keys.device, dtype=torch.bool)

            weight_rows.append(row_weights.to(dtype=state.values.dtype))
            output_rows.append(row_output)
            active_counts.append(active_count)
            max_similarities.append(max_similarity)
            retrieval_valid.append(is_valid)

            access = state.last_access_step[batch_index]
            if step is not None and valid_indices.numel() > 0:
                used = row_weights > 0
                access = torch.where(used, torch.full_like(access, step), access)
            access_rows.append(access)

        weights = torch.stack(weight_rows, dim=0)
        values = torch.stack(output_rows, dim=0)
        next_state = HopfieldCacheState(
            keys=state.keys,
            values=state.values,
            valid=state.valid,
            last_access_step=torch.stack(access_rows, dim=0),
        )
        diagnostics = {
            "active_count": torch.stack(active_counts),
            "max_similarity": torch.stack(max_similarities),
            "retrieval_valid": torch.stack(retrieval_valid),
        }
        return values, weights, next_state, diagnostics

    def write(
        self,
        key: Tensor,
        value: Tensor,
        state: HopfieldCacheState,
        *,
        step: int,
    ) -> tuple[HopfieldCacheState, dict[str, Tensor]]:
        """Write/overwrite a key, use an empty slot, or deterministically evict LRU."""
        batch = self._validate_state(state)
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        self._validate_monotonic_step(step, state)
        if not isinstance(key, Tensor) or tuple(key.shape) != (batch, self.key_dim):
            raise ValueError(f"key must have shape [batch, {self.key_dim}]")
        if not isinstance(value, Tensor) or tuple(value.shape) != (batch, self.value_dim):
            raise ValueError(f"value must have shape [batch, {self.value_dim}]")
        if not torch.is_floating_point(key):
            raise TypeError("key must be floating point")
        if not torch.is_floating_point(value):
            raise TypeError("value must be floating point")
        if key.device != state.keys.device or value.device != state.values.device:
            raise ValueError("key, value and cache state must share a device")

        normalized_key = self._normalize(key.to(dtype=state.keys.dtype), name="key")
        if not torch.is_floating_point(value) or not bool(torch.isfinite(value).all()):
            raise ValueError("value must be a finite floating-point tensor")
        value = value.to(dtype=state.values.dtype)

        key_rows = []
        value_rows = []
        valid_rows = []
        access_rows = []
        selected_slots = []
        overwritten_flags = []
        evicted_flags = []
        evicted_slots = []
        surprises = []
        matched_similarities = []

        for batch_index in range(batch):
            row_keys = state.keys[batch_index].clone()
            row_values = state.values[batch_index].clone()
            row_valid = state.valid[batch_index].clone()
            row_access = state.last_access_step[batch_index].clone()
            valid_indices = torch.nonzero(row_valid, as_tuple=False).flatten()

            if valid_indices.numel() > 0:
                scores = torch.mv(
                    row_keys.index_select(0, valid_indices).float(),
                    normalized_key[batch_index].float(),
                )
                best_position = int(torch.argmax(scores).item())
                best_similarity = scores[best_position]
            else:
                best_position = -1
                best_similarity = torch.tensor(
                    -1.0, device=state.keys.device, dtype=torch.float32
                )

            if valid_indices.numel() > 0 and float(best_similarity.item()) >= self.match_threshold:
                slot = int(valid_indices[best_position].item())
                overwritten = True
                evicted = False
                evicted_slot = -1
                surprise = (1.0 - best_similarity).clamp(min=0.0)
                matched_similarity = best_similarity
            else:
                empty_indices = torch.nonzero(~row_valid, as_tuple=False).flatten()
                if empty_indices.numel() > 0:
                    slot = int(empty_indices[0].item())
                    overwritten = False
                    evicted = False
                    evicted_slot = -1
                else:
                    oldest = row_access.min()
                    candidates = torch.nonzero(row_access == oldest, as_tuple=False).flatten()
                    slot = int(candidates[0].item())
                    overwritten = False
                    evicted = True
                    evicted_slot = slot
                surprise = torch.ones((), device=state.keys.device, dtype=torch.float32)
                matched_similarity = best_similarity

            row_keys[slot] = normalized_key[batch_index]
            row_values[slot] = value[batch_index]
            row_valid[slot] = True
            row_access[slot] = step

            key_rows.append(row_keys)
            value_rows.append(row_values)
            valid_rows.append(row_valid)
            access_rows.append(row_access)
            selected_slots.append(torch.tensor(slot, device=state.keys.device, dtype=torch.long))
            overwritten_flags.append(torch.tensor(overwritten, device=state.keys.device, dtype=torch.bool))
            evicted_flags.append(torch.tensor(evicted, device=state.keys.device, dtype=torch.bool))
            evicted_slots.append(torch.tensor(evicted_slot, device=state.keys.device, dtype=torch.long))
            surprises.append(surprise)
            matched_similarities.append(matched_similarity)

        next_state = HopfieldCacheState(
            keys=torch.stack(key_rows, dim=0),
            values=torch.stack(value_rows, dim=0),
            valid=torch.stack(valid_rows, dim=0),
            last_access_step=torch.stack(access_rows, dim=0),
        )
        diagnostics = {
            "selected_slot": torch.stack(selected_slots),
            "overwritten": torch.stack(overwritten_flags),
            "evicted": torch.stack(evicted_flags),
            "evicted_slot": torch.stack(evicted_slots),
            "surprise": torch.stack(surprises),
            "matched_similarity": torch.stack(matched_similarities),
        }
        return next_state, diagnostics

    @staticmethod
    def state_size_bytes(state: HopfieldCacheState) -> int:
        """Return exact bytes for fixed keys, values, validity and LRU metadata."""
        if not isinstance(state, HopfieldCacheState):
            raise TypeError("state must be a HopfieldCacheState")
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (state.keys, state.values, state.valid, state.last_access_step)
        )


__all__ = ["HopfieldCache", "HopfieldCacheState"]
