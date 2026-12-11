# SPDX-License-Identifier: Apache-2.0
"""V2 bounded exact N-gram copy cache with deterministic LRU replacement.

This reference stores exact integer context tuples and their next-token IDs.
It has no learned hash projection and therefore no key-hash collision risk.
State is fixed by batch size, capacity and N-gram order, not by stream length.
Call reset_stream(clear_cache=True) at document boundaries to prevent
cross-document retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass(frozen=True)
class NgramCacheState:
    contexts: Tensor
    next_tokens: Tensor
    valid: Tensor
    last_access_step: Tensor
    history: Tensor
    history_length: Tensor

    def detach(self) -> "NgramCacheState":
        return NgramCacheState(
            contexts=self.contexts.detach(),
            next_tokens=self.next_tokens.detach(),
            valid=self.valid.detach(),
            last_access_step=self.last_access_step.detach(),
            history=self.history.detach(),
            history_length=self.history_length.detach(),
        )

    def to(self, device: torch.device | str) -> "NgramCacheState":
        return NgramCacheState(
            contexts=self.contexts.to(device=device),
            next_tokens=self.next_tokens.to(device=device),
            valid=self.valid.to(device=device),
            last_access_step=self.last_access_step.to(device=device),
            history=self.history.to(device=device),
            history_length=self.history_length.to(device=device),
        )


class BoundedNgramCopyCache:
    """Exact context-to-next-token table with a bounded per-stream LRU."""

    def __init__(self, *, capacity: int = 256, order: int = 3,
                 vocab_size: Optional[int] = None) -> None:
        for value, name in ((capacity, "capacity"), (order, "order")):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if order < 2:
            raise ValueError("order must be at least 2")
        if vocab_size is not None:
            if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
                raise TypeError("vocab_size must be an integer or None")
            if vocab_size <= 0:
                raise ValueError("vocab_size must be positive")
        self.capacity = capacity
        self.order = order
        self.context_size = order - 1
        self.vocab_size = vocab_size

    def init_state(
        self, batch_size: int, device: torch.device | str
    ) -> NgramCacheState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        target = torch.device(device)
        return NgramCacheState(
            contexts=torch.full(
                (batch_size, self.capacity, self.context_size), -1,
                device=target, dtype=torch.long,
            ),
            next_tokens=torch.full(
                (batch_size, self.capacity), -1, device=target, dtype=torch.long
            ),
            valid=torch.zeros(batch_size, self.capacity, device=target, dtype=torch.bool),
            last_access_step=torch.full(
                (batch_size, self.capacity), -1, device=target, dtype=torch.long
            ),
            history=torch.full(
                (batch_size, self.context_size), -1, device=target, dtype=torch.long
            ),
            history_length=torch.zeros(batch_size, device=target, dtype=torch.long),
        )

    def _validate_state(self, state: NgramCacheState) -> int:
        if not isinstance(state, NgramCacheState):
            raise TypeError("state must be an NgramCacheState")
        if (
            state.contexts.ndim != 3
            or tuple(state.contexts.shape[1:]) != (self.capacity, self.context_size)
            or state.contexts.dtype != torch.long
        ):
            raise ValueError("state.contexts must be int64 [batch, capacity, context_size]")
        batch = state.contexts.shape[0]
        if batch <= 0:
            raise ValueError("state batch cannot be empty")
        expected = (batch, self.capacity)
        if tuple(state.next_tokens.shape) != expected or state.next_tokens.dtype != torch.long:
            raise ValueError("state.next_tokens must be int64 [batch, capacity]")
        if tuple(state.valid.shape) != expected or state.valid.dtype != torch.bool:
            raise ValueError("state.valid must be boolean [batch, capacity]")
        if tuple(state.last_access_step.shape) != expected or state.last_access_step.dtype != torch.long:
            raise ValueError("state.last_access_step must be int64 [batch, capacity]")
        if tuple(state.history.shape) != (batch, self.context_size) or state.history.dtype != torch.long:
            raise ValueError("state.history has an invalid shape or dtype")
        if tuple(state.history_length.shape) != (batch,) or state.history_length.dtype != torch.long:
            raise ValueError("state.history_length must be int64 [batch]")
        tensors = (
            state.next_tokens, state.valid, state.last_access_step,
            state.history, state.history_length,
        )
        if any(t.device != state.contexts.device for t in tensors):
            raise ValueError("all N-gram state tensors must share a device")
        if bool((state.last_access_step[state.valid] < 0).any()):
            raise ValueError("valid entries must have a non-negative last access step")
        if bool((state.last_access_step[~state.valid] != -1).any()):
            raise ValueError("invalid entries must use last_access_step=-1")
        if bool((state.next_tokens[state.valid] < 0).any()):
            raise ValueError("valid entries must contain non-negative next-token IDs")
        if bool((state.next_tokens[~state.valid] != -1).any()):
            raise ValueError("invalid entries must use next_tokens=-1")
        if bool((state.contexts[~state.valid] != -1).any()):
            raise ValueError("invalid entries must use contexts=-1")
        valid_contexts = state.contexts[state.valid]
        if bool((valid_contexts < -1).any()):
            raise ValueError("valid context entries may use only -1 as a padding sentinel")
        for context in valid_contexts.tolist():
            seen_token = False
            for token in context:
                if token >= 0:
                    seen_token = True
                elif seen_token:
                    raise ValueError("stored context padding must be on the left")
        if self.vocab_size is not None:
            if bool((state.next_tokens[state.valid] >= self.vocab_size).any()):
                raise ValueError("cache contains next-token IDs outside vocab_size")
            if bool((valid_contexts >= self.vocab_size).any()):
                raise ValueError("cache contains context IDs outside vocab_size")
        if bool((state.history_length < 0).any() or (state.history_length > self.context_size).any()):
            raise ValueError("history_length is outside the N-gram context range")
        positions = torch.arange(self.context_size, device=state.history.device).unsqueeze(0)
        left_padding = positions < (self.context_size - state.history_length.unsqueeze(1))
        if bool((state.history[left_padding] != -1).any()):
            raise ValueError("history must be left-padded with -1")
        if bool((state.history[~left_padding] < 0).any()):
            raise ValueError("valid history positions must contain token IDs")
        for row in range(batch):
            records = state.contexts[row, state.valid[row]]
            if records.shape[0] > 1:
                for index in range(records.shape[0]):
                    duplicates = (records[index + 1:] == records[index]).all(dim=-1)
                    if bool(duplicates.any()):
                        raise ValueError("duplicate valid N-gram contexts are not canonical")
        return batch

    def _check_tokens(self, tokens: Tensor, *, name: str) -> None:
        if not isinstance(tokens, Tensor) or tokens.dtype != torch.long:
            raise TypeError(f"{name} must be an int64 tensor")
        if bool((tokens < 0).any()):
            raise ValueError(f"{name} must contain non-negative token IDs")
        if self.vocab_size is not None and bool((tokens >= self.vocab_size).any()):
            raise ValueError(f"{name} contains a token ID outside vocab_size")

    @staticmethod
    def _validate_step(step: int) -> int:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        return step

    def _check_monotonic(self, step: int, state: NgramCacheState) -> None:
        for row in range(state.contexts.shape[0]):
            accesses = state.last_access_step[row, state.valid[row]]
            if accesses.numel() and step < int(accesses.max().item()):
                raise ValueError("N-gram cache access step cannot move backwards")

    def observe(
        self,
        tokens: Tensor,
        state: NgramCacheState,
        *,
        start_step: int,
        attention_mask: Optional[Tensor] = None,
    ) -> tuple[NgramCacheState, dict[str, Tensor]]:
        """Observe a right-padded token batch and store prior-context -> token.

        Each valid token writes the exact preceding order-1 context, then moves
        the rolling history forward. Padded positions neither read nor write
        cache entries nor advance history.
        """
        batch = self._validate_state(state)
        self._validate_step(start_step)
        self._check_monotonic(start_step, state)
        if not isinstance(tokens, Tensor) or tokens.ndim != 2 or tokens.shape[0] != batch:
            raise ValueError("tokens must have shape [batch, time]")
        if tokens.device != state.contexts.device:
            raise ValueError("tokens and state must share a device")
        self._check_tokens(tokens, name="tokens")
        time = tokens.shape[1]
        if attention_mask is None:
            mask = torch.ones_like(tokens, dtype=torch.bool)
        else:
            if not isinstance(attention_mask, Tensor) or tuple(attention_mask.shape) != tuple(tokens.shape):
                raise ValueError("attention_mask must match tokens shape")
            if attention_mask.dtype != torch.bool or attention_mask.device != tokens.device:
                raise TypeError("attention_mask must be boolean and share tokens device")
            mask = attention_mask
            lengths = mask.sum(dim=1)
            expected = (
                torch.arange(time, device=tokens.device).unsqueeze(0)
                < lengths.unsqueeze(1)
            )
            if not torch.equal(mask, expected):
                raise ValueError("attention_mask must describe contiguous right-padding")

        contexts = state.contexts.clone()
        next_tokens = state.next_tokens.clone()
        valid = state.valid.clone()
        last_access = state.last_access_step.clone()
        history = state.history.clone()
        history_length = state.history_length.clone()
        written = torch.zeros(batch, device=tokens.device, dtype=torch.long)
        overwritten = torch.zeros_like(written)
        evicted = torch.zeros_like(written)

        for index in range(time):
            for row in range(batch):
                if not bool(mask[row, index]):
                    continue
                context = history[row].clone()
                token = tokens[row, index]
                matches = valid[row] & (contexts[row] == context).all(dim=-1)
                match_indices = torch.nonzero(matches, as_tuple=False).flatten()
                if match_indices.numel() > 0:
                    slot = int(match_indices[0].item())
                    overwritten[row] += 1
                else:
                    empty_indices = torch.nonzero(~valid[row], as_tuple=False).flatten()
                    if empty_indices.numel() > 0:
                        slot = int(empty_indices[0].item())
                    else:
                        oldest = last_access[row].min()
                        candidates = torch.nonzero(
                            last_access[row] == oldest, as_tuple=False
                        ).flatten()
                        slot = int(candidates[0].item())
                        evicted[row] += 1
                contexts[row, slot] = context
                next_tokens[row, slot] = token
                valid[row, slot] = True
                last_access[row, slot] = start_step + index
                written[row] += 1

                history[row] = torch.cat(
                    (history[row, 1:], token.reshape(1)), dim=0
                )
                history_length[row] = torch.clamp(
                    history_length[row] + 1, max=self.context_size
                )

        result = NgramCacheState(
            contexts, next_tokens, valid, last_access, history, history_length
        )
        diagnostics = {
            "written": written,
            "overwritten": overwritten,
            "evicted": evicted,
            "history_length": history_length.clone(),
        }
        return result, diagnostics

    def read(
        self,
        state: NgramCacheState,
        *,
        context: Optional[Tensor] = None,
        step: Optional[int] = None,
    ) -> tuple[Tensor, Tensor, NgramCacheState, dict[str, Tensor]]:
        """Return the exact cached continuation for supplied or current context."""
        batch = self._validate_state(state)
        if step is not None:
            self._validate_step(step)
            self._check_monotonic(step, state)
        query = state.history if context is None else context
        if not isinstance(query, Tensor) or tuple(query.shape) != (
            batch, self.context_size
        ):
            raise ValueError(
                f"context must have shape [batch, {self.context_size}]"
            )
        if query.dtype != torch.long or query.device != state.contexts.device:
            raise TypeError("context must be int64 and share state device")
        if bool((query < -1).any()):
            raise ValueError("context may use -1 only as left-padding")
        if self.vocab_size is not None and bool((query >= self.vocab_size).any()):
            raise ValueError("context contains a token ID outside vocab_size")
        histories = query
        # A -1 after the first non-negative token is not left-padding.
        for row in histories.tolist():
            seen_token = False
            for token in row:
                if token >= 0:
                    seen_token = True
                elif seen_token:
                    raise ValueError("context padding must be on the left")

        predictions = torch.full((batch,), -1, device=query.device, dtype=torch.long)
        found = torch.zeros(batch, device=query.device, dtype=torch.bool)
        matched_slots = torch.full((batch,), -1, device=query.device, dtype=torch.long)
        contexts = state.contexts
        access_rows = []
        for row in range(batch):
            match = state.valid[row] & (contexts[row] == query[row]).all(dim=-1)
            indices = torch.nonzero(match, as_tuple=False).flatten()
            access = state.last_access_step[row]
            if indices.numel() > 0:
                slot = int(indices[0].item())
                predictions[row] = state.next_tokens[row, slot]
                found[row] = True
                matched_slots[row] = slot
                if step is not None:
                    access = access.clone()
                    access[slot] = step
            access_rows.append(access)

        next_state = NgramCacheState(
            contexts=state.contexts,
            next_tokens=state.next_tokens,
            valid=state.valid,
            last_access_step=torch.stack(access_rows, dim=0),
            history=state.history,
            history_length=state.history_length,
        )
        diagnostics = {"matched_slot": matched_slots}
        return predictions, found, next_state, diagnostics

    def reset_stream(
        self, state: NgramCacheState, *, clear_cache: bool = True
    ) -> NgramCacheState:
        """Reset a document/stream; default clears episodic entries as well."""
        batch = self._validate_state(state)
        if not isinstance(clear_cache, bool):
            raise TypeError("clear_cache must be boolean")
        history = torch.full_like(state.history, -1)
        history_length = torch.zeros_like(state.history_length)
        if clear_cache:
            empty = self.init_state(batch, state.contexts.device)
            return NgramCacheState(
                contexts=empty.contexts,
                next_tokens=empty.next_tokens,
                valid=empty.valid,
                last_access_step=empty.last_access_step,
                history=history,
                history_length=history_length,
            )
        return NgramCacheState(
            contexts=state.contexts,
            next_tokens=state.next_tokens,
            valid=state.valid,
            last_access_step=state.last_access_step,
            history=history,
            history_length=history_length,
        )

    @staticmethod
    def state_size_bytes(state: NgramCacheState) -> int:
        if not isinstance(state, NgramCacheState):
            raise TypeError("state must be an NgramCacheState")
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                state.contexts, state.next_tokens, state.valid,
                state.last_access_step, state.history, state.history_length,
            )
        )


__all__ = ["BoundedNgramCopyCache", "NgramCacheState"]
