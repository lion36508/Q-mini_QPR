# SPDX-License-Identifier: Apache-2.0
"""Auxiliary multi-token prediction heads for QZ1 V2.

The ordinary next-token model output is unchanged. These heads are training
auxiliaries that predict future target IDs from the current hidden state.
They do not implement speculative decoding and do not alter inference sampling.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MTPOutput:
    logits: Tensor
    per_horizon_loss: tuple[Tensor, ...]
    valid_target_counts: tuple[Tensor, ...]

    @property
    def loss(self) -> Tensor:
        if not self.per_horizon_loss:
            raise ValueError("MTPOutput has no horizon losses")
        if len(self.per_horizon_loss) != len(self.valid_target_counts):
            raise ValueError("MTP losses and target counts must have equal lengths")
        losses = torch.stack(self.per_horizon_loss)
        active = torch.stack([
            count.to(device=losses.device) > 0
            for count in self.valid_target_counts
        ])
        # Horizons with no valid targets must not dilute the active horizons.
        # logits.sum()*0 keeps a differentiable zero when every horizon is empty.
        active_mean = (
            (losses * active.to(dtype=losses.dtype)).sum()
            / active.sum().clamp_min(1).to(dtype=losses.dtype)
        )
        return active_mean + self.logits.sum() * 0.0


class MultiTokenPredictionHead(nn.Module):
    """One independent causal auxiliary vocabulary head per future horizon."""

    def __init__(self, model_dim: int, vocab_size: int, horizons: int = 2) -> None:
        super().__init__()
        for value, name in (
            (model_dim, "model_dim"),
            (vocab_size, "vocab_size"),
            (horizons, "horizons"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.model_dim = model_dim
        self.vocab_size = vocab_size
        self.horizons = horizons
        self.heads = nn.ModuleList([
            nn.Linear(model_dim, vocab_size) for _ in range(horizons)
        ])

    def forward(self, hidden: Tensor) -> Tensor:
        """Return logits [B,T,H,V]; no future token IDs are read here."""
        if not isinstance(hidden, Tensor) or hidden.ndim != 3:
            raise ValueError("hidden must have shape [batch, time, model_dim]")
        if hidden.shape[-1] != self.model_dim:
            raise ValueError(f"hidden last dimension must be {self.model_dim}")
        if not torch.is_floating_point(hidden):
            raise TypeError("hidden must be floating point")
        if hidden.device != self.heads[0].weight.device or hidden.dtype != self.heads[0].weight.dtype:
            raise TypeError("hidden and MTP parameters must share device and dtype")
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("hidden contains NaN or Inf")
        return torch.stack([head(hidden) for head in self.heads], dim=2)

    def loss(
        self,
        hidden: Tensor,
        token_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        reset_mask: Tensor | None = None,
        ignore_index: int = -100,
    ) -> MTPOutput:
        """Compute independently normalized losses for horizons 1..H.

        For source position t and horizon h (1-indexed), head h-1 predicts
        token_ids[t+h]. A target is valid only when source and target are
        unpadded, and no reset occurs between source and target. Each horizon
        has its own denominator, so sparse longer-horizon support is not
        underweighted by a shared scalar count.
        """
        logits = self(hidden)
        batch, time = token_ids.shape if isinstance(token_ids, Tensor) and token_ids.ndim == 2 else (None, None)
        if batch != hidden.shape[0] or time != hidden.shape[1]:
            raise ValueError("token_ids must have shape [batch, time] matching hidden")
        if token_ids.dtype != torch.long or token_ids.device != hidden.device:
            raise TypeError("token_ids must be int64 on the hidden device")
        if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
            raise TypeError("ignore_index must be an integer")
        if attention_mask is None:
            valid = torch.ones_like(token_ids, dtype=torch.bool)
        else:
            if not isinstance(attention_mask, Tensor) or tuple(attention_mask.shape) != tuple(token_ids.shape):
                raise ValueError("attention_mask must match token_ids shape")
            if attention_mask.dtype != torch.bool or attention_mask.device != hidden.device:
                raise TypeError("attention_mask must be boolean and share token_ids device")
            valid = attention_mask
        if reset_mask is None:
            resets = torch.zeros_like(token_ids, dtype=torch.bool)
        else:
            if not isinstance(reset_mask, Tensor) or tuple(reset_mask.shape) != tuple(token_ids.shape):
                raise ValueError("reset_mask must match token_ids shape")
            if reset_mask.dtype != torch.bool or reset_mask.device != hidden.device:
                raise TypeError("reset_mask must be boolean and share token_ids device")
            resets = reset_mask

        losses: list[Tensor] = []
        counts: list[Tensor] = []
        for horizon in range(1, self.horizons + 1):
            source_end = time - horizon
            if source_end <= 0:
                losses.append(logits.new_zeros(()))
                counts.append(torch.zeros((), device=hidden.device, dtype=torch.long))
                continue
            source_logits = logits[:, :source_end, horizon - 1, :]
            targets = token_ids[:, horizon:]
            mask = valid[:, :source_end] & valid[:, horizon:] & (targets != ignore_index)
            for offset in range(1, horizon + 1):
                mask = mask & (~resets[:, offset:source_end + offset])
            count = mask.sum()
            safe_targets = targets.masked_fill(~mask, ignore_index)
            loss = F.cross_entropy(
                source_logits.reshape(-1, self.vocab_size),
                safe_targets.reshape(-1),
                ignore_index=ignore_index,
                reduction="sum",
            ) / count.clamp_min(1)
            losses.append(loss)
            counts.append(count)
        return MTPOutput(logits, tuple(losses), tuple(counts))


__all__ = ["MTPOutput", "MultiTokenPredictionHead"]
