# SPDX-License-Identifier: Apache-2.0
"""Dormant language adapter, intentionally separate from QZ1CognitiveBrain."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from qmini.core.state_bus import SafeRMSNorm, sanitize_signal


class LanguageBridge(nn.Module):
    """Translate text tokens to sensory-width vectors and latent states to logits.

    This class is not imported or instantiated by QZ1CognitiveBrain. It is a
    separate opt-in component for a later phase after the non-verbal brain has
    been trained and evaluated independently.
    """

    def __init__(
        self,
        vocab_size: int,
        d_obs: int,
        d_model: int,
    ) -> None:
        super().__init__()
        for value, name in (
            (vocab_size, "vocab_size"),
            (d_obs, "d_obs"),
            (d_model, "d_model"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.vocab_size = vocab_size
        self.d_obs = d_obs
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_obs)
        self.input_norm = SafeRMSNorm(d_obs)
        self.to_observation = nn.Linear(d_obs, d_obs)
        self.state_norm = SafeRMSNorm(d_model)
        self.to_vocabulary = nn.Linear(d_model, vocab_size, bias=False)

    def encode_text_to_obs(self, input_ids: Tensor) -> Tensor:
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B,T]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer dtype")
        if input_ids.numel() and (
            int(input_ids.min()) < 0 or int(input_ids.max()) >= self.vocab_size
        ):
            raise ValueError("input_ids contains an out-of-vocabulary token")
        embedded = self.token_embedding(input_ids.to(dtype=torch.long))
        normalized = self.input_norm(embedded)
        return self.to_observation(normalized)

    def decode_state_to_logits(self, latent_state: Tensor) -> Tensor:
        if not isinstance(latent_state, Tensor) or latent_state.ndim != 3:
            raise ValueError("latent_state must have shape [B,T,d_model]")
        if latent_state.shape[-1] != self.d_model:
            raise ValueError(f"latent_state last dimension must be {self.d_model}")
        if not torch.is_floating_point(latent_state):
            raise TypeError("latent_state must be floating point")
        safe_state = sanitize_signal(latent_state)
        return self.to_vocabulary(self.state_norm(safe_state))
