# SPDX-License-Identifier: Apache-2.0
"""Attention-free Q-Mini-LDL causal language-model backbone."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model_block import QMiniLDLBlock


@dataclass(frozen=True)
class QMiniLDLOutput:
    """Stable output contract for causal forward and optional training loss."""

    logits: Tensor
    loss: Optional[Tensor] = None
    states: Optional[tuple[Tensor, ...]] = None
    hidden_states: Optional[Tensor] = None
    power_law_states: Optional[tuple[Tensor, ...]] = None


class QMiniLDLForCausalLM(nn.Module):
    """Small trainable attention-free causal model.

    Input IDs are [batch, time]. Optional labels have the same shape; the
    forward method internally shifts them so logits[:, t] predict labels[:, t+1].
    Per-layer fast-memory states are explicit caller-owned inputs/outputs.
    The module never stores user/session memory internally.
    """

    def __init__(
        self,
        vocab_size: int,
        model_dim: int,
        num_layers: int,
        num_heads: int,
        key_dim: int,
        value_dim: int,
        *,
        ffn_multiplier: float = 2.0,
        dropout: float = 0.0,
        alpha_max: float = 0.999,
        alpha_init: float = 0.95,
        omega_max: float = 4.0,
        tie_embeddings: bool = True,
        ignore_index: int = -100,
        debug_checks: bool = False,
        power_law_poles: int = 0,
    ) -> None:
        super().__init__()
        for value, name in (
            (vocab_size, "vocab_size"),
            (model_dim, "model_dim"),
            (num_layers, "num_layers"),
            (num_heads, "num_heads"),
            (key_dim, "key_dim"),
            (value_dim, "value_dim"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")
        if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
            raise TypeError("ignore_index must be an integer")

        self.vocab_size = vocab_size
        self.model_dim = model_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.ignore_index = ignore_index
        if isinstance(power_law_poles, bool) or not isinstance(power_law_poles, int) or power_law_poles < 0:
            raise ValueError("power_law_poles must be a non-negative integer")
        self.power_law_poles = power_law_poles
        self.tie_embeddings = bool(tie_embeddings)

        self.token_embedding = nn.Embedding(vocab_size, model_dim)
        self.blocks = nn.ModuleList(
            [
                QMiniLDLBlock(
                    model_dim=model_dim,
                    num_heads=num_heads,
                    key_dim=key_dim,
                    value_dim=value_dim,
                    ffn_multiplier=ffn_multiplier,
                    dropout=dropout,
                    alpha_max=alpha_max,
                    alpha_init=alpha_init,
                    omega_max=omega_max,
                    debug_checks=debug_checks,
                    power_law_poles=power_law_poles,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(model_dim)
        self.lm_head = nn.Linear(model_dim, vocab_size, bias=False)
        if self.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def parameter_count(self, *, trainable_only: bool = True) -> int:
        """Return the exact instantiated parameter count."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if (parameter.requires_grad or not trainable_only)
        )

    def _validate_ids(
        self,
        input_ids: Tensor,
        *,
        name: str,
        validate_values: bool = True,
    ) -> None:
        if not isinstance(input_ids, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if input_ids.ndim != 2:
            raise ValueError(f"{name} must have shape [batch, time]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must use torch.int32 or torch.int64")
        if input_ids.device != self.token_embedding.weight.device:
            raise ValueError(f"{name} must be on the same device as model parameters")
        if input_ids.numel() > 0 and validate_values:
            minimum = int(input_ids.min().item())
            maximum = int(input_ids.max().item())
            if name == "input_ids":
                if minimum < 0 or maximum >= self.vocab_size:
                    raise ValueError(
                        f"input_ids must be in [0, {self.vocab_size - 1}]"
                    )
            else:
                invalid = (
                    (input_ids != self.ignore_index)
                    & ((input_ids < 0) | (input_ids >= self.vocab_size))
                )
                if bool(invalid.any()):
                    raise ValueError(
                        f"labels must be in [0, {self.vocab_size - 1}] "
                        f"or equal ignore_index={self.ignore_index}"
                    )


    def inject_exact_feature(
        self,
        feature: Tensor,
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_power_law_states: Optional[Sequence[Optional[Tensor]]] = None,
    ):
        """Write one external feature through every layer's fast memory.

        This bypasses tokenization but not the trainable memory projections.
        Each block performs the bounded orthogonal transport and a beta=1
        exact-write update. State ownership remains with the caller.
        """
        if not isinstance(feature, Tensor):
            raise TypeError("feature must be a torch.Tensor")
        if feature.ndim != 2 or feature.shape[-1] != self.model_dim:
            raise ValueError(f"feature must have shape [batch, {self.model_dim}]")
        if feature.device != self.token_embedding.weight.device:
            raise ValueError("feature and model parameters must share a device")
        if not torch.is_floating_point(feature):
            raise TypeError("feature must use a floating-point dtype")

        if initial_states is None:
            layer_states: tuple[Optional[Tensor], ...] = (None,) * self.num_layers
        else:
            if not isinstance(initial_states, Sequence) or len(initial_states) != self.num_layers:
                raise ValueError(f"initial_states must contain {self.num_layers} entries")
            layer_states = tuple(initial_states)

        if self.power_law_poles > 0:
            if initial_power_law_states is None:
                power_layer_states: tuple[Optional[Tensor], ...] = (None,) * self.num_layers
            else:
                if not isinstance(initial_power_law_states, Sequence) or len(initial_power_law_states) != self.num_layers:
                    raise ValueError(f"initial_power_law_states must contain {self.num_layers} entries")
                power_layer_states = tuple(initial_power_law_states)
        else:
            if initial_power_law_states is not None:
                raise ValueError("initial_power_law_states supplied but power-law branch is disabled")
            power_layer_states = (None,) * self.num_layers

        hidden = feature
        final_states = []
        final_power_states = []
        for block, initial_state, initial_power_state in zip(
            self.blocks, layer_states, power_layer_states
        ):
            result = block.inject_exact(
                hidden,
                initial_state=initial_state,
                initial_power_law_state=initial_power_state,
            )
            if self.power_law_poles > 0:
                hidden, final_state, final_power_state = result
                final_power_states.append(final_power_state)
            else:
                hidden, final_state = result
            final_states.append(final_state)
        if self.power_law_poles > 0:
            return self.final_norm(hidden), tuple(final_states), tuple(final_power_states)
        return self.final_norm(hidden), tuple(final_states)


    def forward(
        self,
        input_ids: Tensor,
        labels: Optional[Tensor] = None,
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        return_states: bool = False,
        return_hidden: bool = False,
        initial_power_law_states: Optional[Sequence[Optional[Tensor]]] = None,
        attention_mask: Optional[Tensor] = None,
        input_context: Optional[Tensor] = None,
        episode_reset: Optional[Tensor] = None,
        validate_input_ids: bool = True,
        validate_attention_mask: bool = True,
    ) -> QMiniLDLOutput:
        if not isinstance(validate_input_ids, bool):
            raise TypeError("validate_input_ids must be boolean")
        if not isinstance(validate_attention_mask, bool):
            raise TypeError("validate_attention_mask must be boolean")
        self._validate_ids(
            input_ids,
            name="input_ids",
            validate_values=validate_input_ids,
        )
        batch, time = input_ids.shape
        if batch <= 0:
            raise ValueError("input_ids batch dimension must be greater than zero")
        if time <= 0:
            raise ValueError("input_ids time dimension must be greater than zero")
        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor) or tuple(attention_mask.shape) != (batch, time):
                raise ValueError(f"attention_mask must have shape {(batch, time)}")
            if attention_mask.dtype != torch.bool or attention_mask.device != input_ids.device:
                raise TypeError("attention_mask must be boolean and share input_ids device")
            # A right-padded row may be entirely inactive in a later chunk.
            # The recurrent memory freezes that row's state at every masked
            # timestep, so fixed-shape batches can safely retain finished rows.
            if validate_attention_mask and not bool(attention_mask.any()):
                raise ValueError("batch must contain at least one valid token")

        if episode_reset is not None:
            if not isinstance(episode_reset, Tensor) or tuple(episode_reset.shape) != (batch, time):
                raise ValueError(f"episode_reset must have shape {(batch, time)}")
            if episode_reset.dtype != torch.bool or episode_reset.device != input_ids.device:
                raise TypeError("episode_reset must be boolean and share input_ids device")

        if labels is not None:
            self._validate_ids(labels, name="labels")
            if tuple(labels.shape) != (batch, time):
                raise ValueError("labels must have the same [batch, time] shape as input_ids")

        if initial_states is None:
            layer_states: tuple[Optional[Tensor], ...] = (None,) * self.num_layers
        else:
            if not isinstance(initial_states, Sequence) or len(initial_states) != self.num_layers:
                raise ValueError(f"initial_states must contain {self.num_layers} entries")
            layer_states = tuple(initial_states)

        if self.power_law_poles > 0:
            if initial_power_law_states is None:
                power_layer_states: tuple[Optional[Tensor], ...] = (None,) * self.num_layers
            else:
                if not isinstance(initial_power_law_states, Sequence) or len(initial_power_law_states) != self.num_layers:
                    raise ValueError(f"initial_power_law_states must contain {self.num_layers} entries")
                power_layer_states = tuple(initial_power_law_states)
        else:
            if initial_power_law_states is not None:
                raise ValueError("initial_power_law_states supplied but power-law branch is disabled")
            power_layer_states = (None,) * self.num_layers

        hidden = self.token_embedding(input_ids.to(dtype=torch.long))
        if input_context is not None:
            if not isinstance(input_context, Tensor) or tuple(input_context.shape) != tuple(hidden.shape):
                raise ValueError(f"input_context must have shape {tuple(hidden.shape)}")
            if not torch.is_floating_point(input_context):
                raise TypeError("input_context must be floating point")
            if input_context.device != hidden.device:
                raise ValueError("input_context and input_ids must share a device")
            context = torch.nan_to_num(input_context.to(dtype=hidden.dtype), nan=0.0, posinf=1.0e4, neginf=-1.0e4).clamp(min=-1.0e4, max=1.0e4)
            hidden = hidden + context
        final_states = []
        final_power_states = []
        for block, initial_state, initial_power_state in zip(
            self.blocks, layer_states, power_layer_states
        ):
            result = block(
                hidden,
                initial_state=initial_state,
                initial_power_law_state=initial_power_state,
                return_state=True,
                valid_mask=attention_mask,
                reset_mask=episode_reset,
            )
            if self.power_law_poles > 0:
                hidden, final_state, final_power_state = result
                final_power_states.append(final_power_state)
            else:
                hidden, final_state = result
            final_states.append(final_state)

        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            if time < 2:
                raise ValueError("at least two time steps are required to compute shifted next-token loss")
            shifted_logits = logits[:, :-1, :].contiguous()
            shifted_labels = labels[:, 1:].to(dtype=torch.long).contiguous()
            if attention_mask is not None:
                valid_transition = attention_mask[:, :-1] & attention_mask[:, 1:]
            else:
                valid_transition = torch.ones(
                    (batch, time - 1), dtype=torch.bool, device=input_ids.device
                )
            if episode_reset is not None:
                valid_transition = valid_transition & (~episode_reset[:, 1:])
            shifted_labels = shifted_labels.masked_fill(~valid_transition, self.ignore_index)
            valid_count = int((shifted_labels != self.ignore_index).sum().item())
            if valid_count == 0:
                loss = shifted_logits.sum() * 0.0
            else:
                loss = F.cross_entropy(
                    shifted_logits.view(-1, self.vocab_size),
                    shifted_labels.view(-1),
                    ignore_index=self.ignore_index,
                )

        return QMiniLDLOutput(
            logits=logits,
            loss=loss,
            states=tuple(final_states) if return_states else None,
            hidden_states=hidden if return_hidden else None,
            power_law_states=(tuple(final_power_states) if return_states and self.power_law_poles > 0 else None),
        )
