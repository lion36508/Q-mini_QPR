# SPDX-License-Identifier: Apache-2.0
"""Environment-free JSONL conversation reader and dense batch collator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

import torch

from qz1.conversation_tokenizer import ByteConversationTokenizer, IGNORE_INDEX


def iter_conversation_jsonl(
    path: str | Path,
    tokenizer: ByteConversationTokenizer,
    *,
    assistant_only_loss: bool = True,
    max_conversation_tokens: Optional[int] = 32_768,
) -> Iterator[dict[str, list[int]]]:
    """Yield serialized conversations from JSONL; no synthetic examples are made."""
    if not isinstance(tokenizer, ByteConversationTokenizer):
        raise TypeError("tokenizer must be a ByteConversationTokenizer")
    if max_conversation_tokens is not None and (
        isinstance(max_conversation_tokens, bool)
        or not isinstance(max_conversation_tokens, int)
        or max_conversation_tokens < 2
    ):
        raise ValueError("max_conversation_tokens must be None or an integer >= 2")
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{source}:{line_number}: invalid JSONL record"
                ) from exc
            if not isinstance(record, dict) or set(record) != {"messages"}:
                raise ValueError(
                    f"{source}:{line_number}: expected exactly a messages field"
                )
            encoded = tokenizer.encode_messages(
                record["messages"],
                assistant_only_loss=assistant_only_loss,
            )
            if (
                max_conversation_tokens is not None
                and len(encoded["input_ids"]) > max_conversation_tokens
            ):
                raise ValueError(
                    f"{source}:{line_number}: conversation has "
                    f"{len(encoded['input_ids'])} tokens; configured limit is "
                    f"{max_conversation_tokens}. Split at complete message/turn boundaries."
                )
            yield encoded


def collate_conversations(
    examples: Sequence[Mapping[str, Sequence[int]]],
    *,
    pad_token_id: int = 256,
) -> dict[str, torch.Tensor]:
    """Right-pad token IDs, mask padding, and ignore padded language labels."""
    if not examples:
        raise ValueError("examples must be non-empty")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise TypeError("pad_token_id must be an integer")
    if not 0 <= pad_token_id < 272:
        raise ValueError("pad_token_id must be in the tokenizer vocabulary")

    lengths: list[int] = []
    for index, example in enumerate(examples):
        if not isinstance(example, Mapping):
            raise TypeError(f"examples[{index}] must be a mapping")
        if set(example) != {"input_ids", "labels"}:
            raise ValueError(
                f"examples[{index}] must contain input_ids and labels"
            )
        ids = example["input_ids"]
        labels = example["labels"]
        if len(ids) < 2 or len(ids) != len(labels):
            raise ValueError(f"examples[{index}] has invalid token/label lengths")
        for token in ids:
            if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < 272:
                raise ValueError(f"examples[{index}] contains an invalid token ID")
        for label in labels:
            if isinstance(label, bool) or not isinstance(label, int):
                raise TypeError(f"examples[{index}] contains a non-integer label")
            if label != IGNORE_INDEX and not 0 <= label < 272:
                raise ValueError(f"examples[{index}] contains an invalid label")
        lengths.append(len(ids))

    max_length = max(lengths)
    batch = len(examples)
    input_ids = torch.full((batch, max_length), pad_token_id, dtype=torch.long)
    labels = torch.full((batch, max_length), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((batch, max_length), dtype=torch.bool)

    for row, example in enumerate(examples):
        length = lengths[row]
        input_ids[row, :length] = torch.tensor(example["input_ids"], dtype=torch.long)
        labels[row, :length] = torch.tensor(example["labels"], dtype=torch.long)
        attention_mask[row, :length] = True

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


__all__ = ["collate_conversations", "iter_conversation_jsonl"]
