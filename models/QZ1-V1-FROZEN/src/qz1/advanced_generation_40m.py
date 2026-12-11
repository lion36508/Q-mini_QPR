# SPDX-License-Identifier: Apache-2.0
"""Conversation generation for the integrated QZ1 Advanced Brain+Memory model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import torch
from torch import Tensor

from .advanced_brain_40m import (
    QZ1AdvancedBrain40M,
    QZ1AdvancedMemoryState,
)
from .conversation_tokenizer import ByteConversationTokenizer, SPECIAL_TOKEN_IDS
from .generation import GenerationConfig, _sample_next_token


@dataclass(frozen=True)
class QZ1AdvancedChatResult:
    """One assistant response paired with its full, serializable advanced state."""

    text: str
    generated_token_ids: tuple[int, ...]
    prompt_token_count: int
    finished: bool
    memory_state: QZ1AdvancedMemoryState


class QZ1AdvancedBrainGenerator:
    """Run autoregressive chat without dropping the new memory adapters.

    The generator deliberately does not dispatch external tools or ALU calls.
    It returns ordinary assistant text and caller-owned memory. Exact ALU
    execution remains behind the separate verified controller/runtime API.
    """

    def __init__(
        self,
        model: QZ1AdvancedBrain40M,
        tokenizer: Optional[ByteConversationTokenizer] = None,
    ) -> None:
        if not isinstance(model, QZ1AdvancedBrain40M):
            raise TypeError("model must be a QZ1AdvancedBrain40M instance")
        selected = ByteConversationTokenizer() if tokenizer is None else tokenizer
        if not isinstance(selected, ByteConversationTokenizer):
            raise TypeError("tokenizer must be ByteConversationTokenizer")
        if model.base.config.vocab_size != selected.vocab_size:
            raise ValueError("advanced model and tokenizer vocabularies do not match")
        self.model = model
        self.tokenizer = selected

    @torch.no_grad()
    def generate_reply(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        memory_state: Optional[QZ1AdvancedMemoryState] = None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        images: Optional[Tensor] = None,
        audio_waveform: Optional[Tensor] = None,
    ) -> QZ1AdvancedChatResult:
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        device = next(self.model.parameters()).device
        if memory_state is None:
            memory_state = self.model.initial_memory_state(1, device=device)
        if not isinstance(memory_state, QZ1AdvancedMemoryState):
            raise TypeError("memory_state must be QZ1AdvancedMemoryState")
        if memory_state.base_state.model_fingerprint != self.model.base.session_fingerprint:
            raise ValueError("advanced chat memory belongs to a different model checkpoint")
        if memory_state.hopfield_state.keys.shape[0] != 1:
            raise ValueError("chat generation supports one conversation per memory state")

        continuing = any(
            item is not None for item in memory_state.base_state.layer_states
        )
        prompt = self.tokenizer.encode_prompt(messages, add_bos=not continuing)
        input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=SPECIAL_TOKEN_IDS["message_end"],
            pad_token_id=SPECIAL_TOKEN_IDS["pad"],
            allowed_token_ids=tuple(range(256)) + (
                SPECIAL_TOKEN_IDS["message_end"],
            ),
        )

        was_training = self.model.training
        self.model.eval()
        state = memory_state.to(device)
        generated: list[int] = []
        finished = False
        try:
            run = self.model.forward_with_memory_state(
                input_ids,
                state,
                images=images,
                audio_waveform=audio_waveform,
            )
            state = run.memory_state
            logits = run.output.logits[:, -1, :]
            for _ in range(config.max_new_tokens):
                next_token = _sample_next_token(logits, config)
                token_id = int(next_token[0, 0].item())
                generated.append(token_id)
                if token_id == config.eos_token_id:
                    finished = True
                    run = self.model.forward_with_memory_state(next_token, state)
                    state = run.memory_state
                    break
                run = self.model.forward_with_memory_state(next_token, state)
                state = run.memory_state
                logits = run.output.logits[:, -1, :]
            if not finished:
                delimiter = torch.tensor(
                    [[SPECIAL_TOKEN_IDS["message_end"]]],
                    dtype=torch.long,
                    device=device,
                )
                run = self.model.forward_with_memory_state(delimiter, state)
                state = run.memory_state
        finally:
            self.model.train(was_training)

        return QZ1AdvancedChatResult(
            text=self.tokenizer.decode(generated, skip_special_tokens=True),
            generated_token_ids=tuple(generated),
            prompt_token_count=len(prompt),
            finished=finished,
            memory_state=state,
        )


__all__ = [
    "QZ1AdvancedBrainGenerator",
    "QZ1AdvancedChatResult",
]
