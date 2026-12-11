# SPDX-License-Identifier: Apache-2.0
"""Caller-owned runtime composing ZAME6 with optional bounded memory caches.

Hopfield retrieval is read before the current key/value is written. N-gram
observation occurs after the current token arrives, then a next-token
suggestion is queried from the updated bounded table. Neither cache silently
overrides the ZAME6 output; callers receive explicit results and diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from .hopfield import HopfieldCache, HopfieldCacheState
from .ngram_copy import BoundedNgramCopyCache, NgramCacheState
from .zame6 import ZAME6, ZAME6Config, ZAME6State


@dataclass(frozen=True)
class ZAME6MemoryRuntimeConfig:
    core: ZAME6Config
    enable_hopfield: bool = True
    hopfield_capacity: int = 64
    hopfield_temperature: float = 0.1
    hopfield_match_threshold: float = 0.95
    enable_ngram: bool = True
    ngram_capacity: int = 256
    ngram_order: int = 3
    vocab_size: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.core, ZAME6Config):
            raise TypeError("core must be a ZAME6Config")
        for value, name in (
            (self.enable_hopfield, "enable_hopfield"),
            (self.enable_ngram, "enable_ngram"),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a bool")
        for value, name in (
            (self.hopfield_capacity, "hopfield_capacity"),
            (self.ngram_capacity, "ngram_capacity"),
            (self.ngram_order, "ngram_order"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.ngram_order < 2:
            raise ValueError("ngram_order must be at least 2")
        if self.enable_ngram and self.vocab_size is not None:
            if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int) or self.vocab_size <= 0:
                raise ValueError("vocab_size must be a positive integer or None")
        if self.enable_hopfield:
            for number, name in (
                (self.hopfield_temperature, "hopfield_temperature"),
                (self.hopfield_match_threshold, "hopfield_match_threshold"),
            ):
                if isinstance(number, bool) or not isinstance(number, (int, float)):
                    raise TypeError(f"{name} must be numeric")


@dataclass(frozen=True)
class ZAME6MemoryRuntimeState:
    core: ZAME6State
    hopfield: Optional[HopfieldCacheState]
    ngram: Optional[NgramCacheState]
    step: int

    def detach(self) -> "ZAME6MemoryRuntimeState":
        return ZAME6MemoryRuntimeState(
            self.core.detach(),
            None if self.hopfield is None else HopfieldCacheState(
                self.hopfield.keys.detach(),
                self.hopfield.values.detach(),
                self.hopfield.valid.detach(),
                self.hopfield.last_access_step.detach(),
            ),
            None if self.ngram is None else self.ngram.detach(),
            self.step,
        )

    def to(
        self,
        device: torch.device | str,
        dtype: Optional[torch.dtype] = None,
    ) -> "ZAME6MemoryRuntimeState":
        return ZAME6MemoryRuntimeState(
            self.core.to(device, dtype),
            None if self.hopfield is None else self.hopfield.to(device, dtype),
            None if self.ngram is None else self.ngram.to(device),
            self.step,
        )


class ZAME6MemoryRuntime(torch.nn.Module):
    """ZAME6 Delta core plus optional episodic and exact-copy cache lifecycle."""

    def __init__(self, config: ZAME6MemoryRuntimeConfig) -> None:
        super().__init__()
        if not isinstance(config, ZAME6MemoryRuntimeConfig):
            raise TypeError("config must be a ZAME6MemoryRuntimeConfig")
        self.config = config
        self.core = ZAME6(config.core)
        c = config.core
        self.hopfield_cache = (
            HopfieldCache(
                capacity=config.hopfield_capacity,
                key_dim=c.num_heads * c.key_dim,
                value_dim=c.num_heads * c.value_dim,
                temperature=config.hopfield_temperature,
                match_threshold=config.hopfield_match_threshold,
            )
            if config.enable_hopfield else None
        )
        self.ngram_cache = (
            BoundedNgramCopyCache(
                capacity=config.ngram_capacity,
                order=config.ngram_order,
                vocab_size=config.vocab_size,
            )
            if config.enable_ngram else None
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: Optional[torch.dtype] = None,
    ) -> ZAME6MemoryRuntimeState:
        core_state = self.core.init_state(batch_size, device, dtype)
        hop_state = (
            self.hopfield_cache.init_state(batch_size, device, dtype)
            if self.hopfield_cache is not None else None
        )
        ngram_state = (
            self.ngram_cache.init_state(batch_size, device)
            if self.ngram_cache is not None else None
        )
        return ZAME6MemoryRuntimeState(core_state, hop_state, ngram_state, 0)

    def _validate_state(self, state: ZAME6MemoryRuntimeState, batch: int, device, dtype) -> None:
        if not isinstance(state, ZAME6MemoryRuntimeState):
            raise TypeError("state must be a ZAME6MemoryRuntimeState")
        if isinstance(state.step, bool) or not isinstance(state.step, int) or state.step < 0:
            raise ValueError("state.step must be a non-negative integer")
        self.core._validate_state(state.core, batch, device, dtype)
        if self.hopfield_cache is None:
            if state.hopfield is not None:
                raise ValueError("Hopfield state supplied while Hopfield cache is disabled")
        else:
            if state.hopfield is None:
                raise ValueError("Hopfield cache state is required")
            self.hopfield_cache._validate_state(state.hopfield)
            if state.hopfield.keys.shape[0] != batch or state.hopfield.keys.device != device:
                raise ValueError("Hopfield state batch/device mismatch")
        if self.ngram_cache is None:
            if state.ngram is not None:
                raise ValueError("N-gram state supplied while N-gram cache is disabled")
        else:
            if state.ngram is None:
                raise ValueError("N-gram cache state is required")
            self.ngram_cache._validate_state(state.ngram)
            if state.ngram.contexts.shape[0] != batch or state.ngram.contexts.device != device:
                raise ValueError("N-gram state batch/device mismatch")


    def reset_stream(
        self,
        state: ZAME6MemoryRuntimeState,
        rows: Tensor,
        *,
        clear_cache: bool = True,
    ) -> ZAME6MemoryRuntimeState:
        """Reset selected batch streams without disturbing other conversations.

        The recurrent Delta state, Hopfield cache and N-gram table/history are
        cleared for rows marked True. The monotonic global event counter is
        retained; this avoids reusing cache timestamps when only one row resets.
        """
        if not isinstance(state, ZAME6MemoryRuntimeState):
            raise TypeError("state must be a ZAME6MemoryRuntimeState")
        if not isinstance(rows, Tensor) or rows.dtype != torch.bool:
            raise TypeError("rows must be a boolean tensor")
        if tuple(rows.shape) != (state.core.memory.shape[0],):
            raise ValueError("rows must have shape [batch]")
        if rows.device != state.core.memory.device:
            raise ValueError("rows and state must share a device")
        if not isinstance(clear_cache, bool):
            raise TypeError("clear_cache must be a bool")

        core_mask = rows.view(-1, 1, 1, 1, 1)
        core_counts_mask = rows.view(-1, 1, 1)
        next_core = ZAME6State(
            memory=torch.where(core_mask, torch.zeros_like(state.core.memory), state.core.memory),
            write_counts=torch.where(
                core_counts_mask,
                torch.zeros_like(state.core.write_counts),
                state.core.write_counts,
            ),
        )

        next_hopfield = state.hopfield
        if self.hopfield_cache is not None:
            if state.hopfield is None:
                raise ValueError("Hopfield cache state is required")
            hop_mask = rows.view(-1, 1)
            next_hopfield = HopfieldCacheState(
                keys=torch.where(
                    hop_mask.unsqueeze(-1),
                    torch.zeros_like(state.hopfield.keys),
                    state.hopfield.keys,
                ),
                values=torch.where(
                    hop_mask.unsqueeze(-1),
                    torch.zeros_like(state.hopfield.values),
                    state.hopfield.values,
                ),
                valid=torch.where(
                    hop_mask,
                    torch.zeros_like(state.hopfield.valid),
                    state.hopfield.valid,
                ),
                last_access_step=torch.where(
                    hop_mask,
                    torch.full_like(state.hopfield.last_access_step, -1),
                    state.hopfield.last_access_step,
                ),
            )

        next_ngram = state.ngram
        if self.ngram_cache is not None:
            if state.ngram is None:
                raise ValueError("N-gram cache state is required")
            empty = self.ngram_cache.init_state(
                state.ngram.contexts.shape[0],
                state.ngram.contexts.device,
            )
            row3 = rows.view(-1, 1, 1)
            row2 = rows.view(-1, 1)
            next_ngram = NgramCacheState(
                contexts=torch.where(row3, empty.contexts, state.ngram.contexts)
                    if clear_cache else state.ngram.contexts,
                next_tokens=torch.where(row2, empty.next_tokens, state.ngram.next_tokens)
                    if clear_cache else state.ngram.next_tokens,
                valid=torch.where(row2, empty.valid, state.ngram.valid)
                    if clear_cache else state.ngram.valid,
                last_access_step=torch.where(
                    row2, empty.last_access_step, state.ngram.last_access_step
                ) if clear_cache else state.ngram.last_access_step,
                history=torch.where(
                    rows.view(-1, 1), empty.history, state.ngram.history
                ),
                history_length=torch.where(
                    rows, empty.history_length, state.ngram.history_length
                ),
            )

        return ZAME6MemoryRuntimeState(
            core=next_core,
            hopfield=next_hopfield,
            ngram=next_ngram,
            step=state.step,
        )


    def forward_step(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        state: Optional[ZAME6MemoryRuntimeState] = None,
        *,
        input_token_ids: Optional[Tensor] = None,
        beta=None,
        return_core_aux: bool = False,
    ):
        if not isinstance(query, Tensor) or query.ndim != 3:
            raise ValueError("query must have shape [batch, heads, key_dim]")
        batch = query.shape[0]
        if state is None:
            state = self.init_state(batch, query.device, query.dtype)
        self._validate_state(state, batch, query.device, query.dtype)
        if self.ngram_cache is not None:
            if not isinstance(input_token_ids, Tensor) or tuple(input_token_ids.shape) != (batch,):
                raise ValueError("input_token_ids with shape [batch] is required when N-gram cache is enabled")
            if input_token_ids.dtype != torch.long or input_token_ids.device != query.device:
                raise TypeError("input_token_ids must be int64 and share query device")
        elif input_token_ids is not None:
            raise ValueError("input_token_ids supplied while N-gram cache is disabled")

        diagnostics: dict[str, object] = {}
        next_hopfield = state.hopfield
        if self.hopfield_cache is not None:
            # Read old experience before writing the current (key,value) fact.
            query_flat = query.reshape(batch, -1)
            retrieved, weights, next_hopfield, read_diag = self.hopfield_cache.read(
                query_flat, state.hopfield, step=state.step
            )
            diagnostics["hopfield_value"] = retrieved.reshape(
                batch, self.config.core.num_heads, self.config.core.value_dim
            )
            diagnostics["hopfield_weights"] = weights
            diagnostics["hopfield_read"] = read_diag

        if return_core_aux:
            core_output, core_state, core_diag = self.core.forward_step(
                query, key, value, state.core, beta=beta, return_aux=True
            )
            diagnostics["core"] = core_diag
        else:
            core_output, core_state = self.core.forward_step(
                query, key, value, state.core, beta=beta
            )

        if self.hopfield_cache is not None:
            key_flat = key.reshape(batch, -1)
            value_flat = value.reshape(batch, -1)
            next_hopfield, write_diag = self.hopfield_cache.write(
                key_flat, value_flat, next_hopfield, step=state.step
            )
            diagnostics["hopfield_write"] = write_diag

        next_ngram = state.ngram
        if self.ngram_cache is not None:
            next_ngram, observe_diag = self.ngram_cache.observe(
                input_token_ids.reshape(batch, 1),
                next_ngram,
                start_step=state.step,
            )
            suggestion, found, next_ngram, read_diag = self.ngram_cache.read(
                next_ngram, step=state.step
            )
            diagnostics["ngram_suggestion"] = suggestion
            diagnostics["ngram_found"] = found
            diagnostics["ngram_observe"] = observe_diag
            diagnostics["ngram_read"] = read_diag

        next_state = ZAME6MemoryRuntimeState(
            core=core_state,
            hopfield=next_hopfield,
            ngram=next_ngram,
            step=state.step + 1,
        )
        return core_output, next_state, diagnostics


__all__ = [
    "ZAME6MemoryRuntimeConfig",
    "ZAME6MemoryRuntimeState",
    "ZAME6MemoryRuntime",
]
