# SPDX-License-Identifier: Apache-2.0
"""Conversation-oriented inference API for QZ1 Brain + Internal Memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import torch

from .brain_memory_40m import (
    QZ1BrainMemory40M,
    QZ1BrainMemoryState,
)
from .conversation_tokenizer import ByteConversationTokenizer, SPECIAL_TOKEN_IDS
from .generation import (
    GenerationConfig,
    QMiniLDLV4Generator,
)


@dataclass(frozen=True)
class QZ1ChatResult:
    """One assistant response and the next conversation memory state."""

    text: str
    generated_token_ids: tuple[int, ...]
    prompt_token_count: int
    finished: bool
    memory_state: QZ1BrainMemoryState


class QZ1BrainMemoryGenerator:
    """Format chat messages and run recurrent autoregressive generation.

    This inference boundary is independent of any Environment. It does not
    execute ALU calls or external actions. Cognitive controller dispatch is
    deliberately disabled here until those heads have been trained and
    independently verified with Stage-2 traces.
    """

    def __init__(
        self,
        model: QZ1BrainMemory40M,
        tokenizer: Optional[ByteConversationTokenizer] = None,
    ) -> None:
        if not isinstance(model, QZ1BrainMemory40M):
            raise TypeError("model must be a QZ1BrainMemory40M instance")
        if tokenizer is None:
            tokenizer = ByteConversationTokenizer()
        if not isinstance(tokenizer, ByteConversationTokenizer):
            raise TypeError("tokenizer must be a ByteConversationTokenizer")
        if model.config.vocab_size != tokenizer.vocab_size:
            raise ValueError("model and tokenizer vocabulary sizes do not match")
        self.model = model
        self.tokenizer = tokenizer
        self._generator = QMiniLDLV4Generator(model)

    @torch.no_grad()
    def generate_reply(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        memory_state: Optional[QZ1BrainMemoryState] = None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> QZ1ChatResult:
        """Generate one assistant reply and return its explicit fast memory."""
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if memory_state is None:
            memory_state = self.model.initial_memory_state(batch_size=1)
        if not isinstance(memory_state, QZ1BrainMemoryState):
            raise TypeError("memory_state must be a QZ1BrainMemoryState")
        if memory_state.format != self.model.MEMORY_STATE_FORMAT:
            raise ValueError("unsupported Brain+Memory state format")
        if memory_state.batch_size not in (None, 1):
            raise ValueError("chat generation supports exactly one conversation per state")
        continuing_stream = any(
            state is not None for state in memory_state.layer_states
        )
        prompt_ids = self.tokenizer.encode_prompt(
            messages,
            add_bos=not continuing_stream,
        )
        device = next(self.model.parameters()).device
        memory_state = memory_state.to(device)
        input_ids = torch.tensor(
            [prompt_ids], dtype=torch.long, device=device
        )
        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=SPECIAL_TOKEN_IDS["message_end"],
            pad_token_id=SPECIAL_TOKEN_IDS["pad"],
        )

        was_training = self.model.training
        self.model.eval()
        try:
            result = self._generator.generate(
                input_ids,
                config,
                initial_states=memory_state.layer_states,
            )
        finally:
            self.model.train(was_training)

        ids = tuple(int(value) for value in result.new_tokens[0].detach().cpu().tolist())
        next_state = QZ1BrainMemoryState(
            format=self.model.MEMORY_STATE_FORMAT,
            batch_size=1,
            layer_states=tuple(result.states),
        )
        if not bool(result.finished[0].item()):
            # Max-token truncation must not leave the recurrent stream inside
            # an unfinished assistant message. Close the message in memory;
            # the forced delimiter is not shown as generated natural text.
            closing = torch.tensor(
                [[SPECIAL_TOKEN_IDS["message_end"]]],
                dtype=torch.long,
                device=device,
            )
            closed = self.model.forward_with_memory_state(
                closing,
                next_state,
            )
            next_state = closed.memory_state
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return QZ1ChatResult(
            text=text,
            generated_token_ids=ids,
            prompt_token_count=len(prompt_ids),
            finished=bool(result.finished[0].item()),
            memory_state=next_state,
        )


__all__ = [
    "QZ1BrainMemoryGenerator",
    "QZ1ChatResult",
]
