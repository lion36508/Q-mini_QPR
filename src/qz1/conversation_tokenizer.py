# SPDX-License-Identifier: Apache-2.0
"""Fixed-vocabulary UTF-8 byte tokenizer and role-aware conversation format.

No corpus is needed to initialize this tokenizer.  It deliberately does not
pretend to be a trained BPE tokenizer: normal text is represented as UTF-8
bytes and the remaining IDs are explicit structural tokens.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence


FORMAT = "qz1-byte-conversation-tokenizer-v1"
IGNORE_INDEX = -100

SPECIAL_TOKEN_IDS = {
    "pad": 256,
    "bos": 257,
    "eos": 258,
    "message_start": 259,
    "message_end": 260,
    "system": 261,
    "user": 262,
    "assistant": 263,
    "developer": 264,
    "tool": 265,
    "think": 266,
    "call_alu": 267,
    "emit": 268,
    "alu_result": 269,
    "separator": 270,
    "unknown": 271,
}
ROLE_TOKEN_IDS = {
    "system": SPECIAL_TOKEN_IDS["system"],
    "user": SPECIAL_TOKEN_IDS["user"],
    "assistant": SPECIAL_TOKEN_IDS["assistant"],
    "developer": SPECIAL_TOKEN_IDS["developer"],
    "tool": SPECIAL_TOKEN_IDS["tool"],
}
SPECIAL_ID_TO_TEXT = {
    value: f"<|{key}|>" for key, value in SPECIAL_TOKEN_IDS.items()
}


class ByteConversationTokenizer:
    """Stable 272-ID vocabulary with assistant-only causal training labels."""

    vocab_size = 272
    pad_token_id = SPECIAL_TOKEN_IDS["pad"]
    bos_token_id = SPECIAL_TOKEN_IDS["bos"]
    eos_token_id = SPECIAL_TOKEN_IDS["eos"]
    ignore_index = IGNORE_INDEX

    def to_dict(self) -> dict[str, object]:
        return {
            "format": FORMAT,
            "vocab_size": self.vocab_size,
            "encoding": "UTF-8 raw bytes; byte value is token ID 0..255",
            "special_token_ids": dict(SPECIAL_TOKEN_IDS),
            "roles": dict(ROLE_TOKEN_IDS),
            "training_labels": "assistant role/content/message_end; others -100",
        }

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ByteConversationTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("format") != FORMAT:
            raise ValueError("unsupported conversation tokenizer format")
        if payload.get("vocab_size") != cls.vocab_size:
            raise ValueError("tokenizer vocabulary size mismatch")
        if payload.get("special_token_ids") != SPECIAL_TOKEN_IDS:
            raise ValueError("tokenizer special-token mapping mismatch")
        return cls()

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return list(text.encode("utf-8"))

    def encode_messages(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        assistant_only_loss: bool = True,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> dict[str, list[int]]:
        """Serialize one conversation and produce shifted-loss-compatible labels.

        The model shifts labels internally.  Therefore a supervised label at
        index t is the token that the logits at index t-1 must predict.
        User/system content is context only by default; assistant role,
        assistant content and message end are supervised.
        """
        if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
            raise TypeError("messages must be a sequence of message mappings")
        if not messages:
            raise ValueError("a conversation must contain at least one message")
        if not isinstance(assistant_only_loss, bool):
            raise TypeError("assistant_only_loss must be boolean")

        input_ids: list[int] = []
        labels: list[int] = []

        def append(token_id: int, supervised: bool) -> None:
            input_ids.append(token_id)
            labels.append(token_id if supervised else IGNORE_INDEX)

        if add_bos:
            append(self.bos_token_id, False)

        final_role = None
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise TypeError(f"messages[{index}] must be a mapping")
            if set(message) != {"role", "content"}:
                raise ValueError(
                    f"messages[{index}] must contain exactly role and content"
                )
            role = message["role"]
            content = message["content"]
            if not isinstance(role, str) or role not in ROLE_TOKEN_IDS:
                raise ValueError(f"messages[{index}].role is unsupported")
            if not isinstance(content, str):
                raise TypeError(f"messages[{index}].content must be a string")
            final_role = role
            supervise = (role == "assistant") if assistant_only_loss else True
            append(SPECIAL_TOKEN_IDS["message_start"], False)
            append(ROLE_TOKEN_IDS[role], supervise)
            for byte_value in content.encode("utf-8"):
                append(byte_value, supervise)
            append(SPECIAL_TOKEN_IDS["message_end"], supervise)

        if add_eos and final_role == "assistant":
            append(self.eos_token_id, not assistant_only_loss or final_role == "assistant")

        if len(input_ids) < 2:
            raise ValueError("serialized conversation must contain at least two tokens")
        if not any(label != IGNORE_INDEX for label in labels[1:]):
            raise ValueError("conversation contains no supervised next-token targets")
        return {
            "input_ids": input_ids,
            "labels": labels,
        }

    def encode_prompt(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        add_bos: bool = True,
    ) -> list[int]:
        """Encode a conversation history and append the fixed assistant prefix.

        The last message must be a user message. The assistant prefix is part
        of the input prompt; generation predicts the first assistant content
        byte. The model does not have to invent protocol delimiters.
        """
        if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
            raise TypeError("messages must be a sequence of message mappings")
        if not messages:
            raise ValueError("prompt requires at least one message")
        if not isinstance(add_bos, bool):
            raise TypeError("add_bos must be boolean")
        token_ids = [self.bos_token_id] if add_bos else []
        last_role = None
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
                raise ValueError(
                    f"messages[{index}] must contain exactly role and content"
                )
            role = message["role"]
            content = message["content"]
            if not isinstance(role, str) or role not in ROLE_TOKEN_IDS:
                raise ValueError(f"messages[{index}].role is unsupported")
            if not isinstance(content, str):
                raise TypeError(f"messages[{index}].content must be a string")
            token_ids.extend((
                SPECIAL_TOKEN_IDS["message_start"],
                ROLE_TOKEN_IDS[role],
            ))
            token_ids.extend(content.encode("utf-8"))
            token_ids.append(SPECIAL_TOKEN_IDS["message_end"])
            last_role = role
        if last_role != "user":
            raise ValueError("the final prompt message must have role='user'")
        token_ids.extend((
            SPECIAL_TOKEN_IDS["message_start"],
            ROLE_TOKEN_IDS["assistant"],
        ))
        return token_ids

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(token_ids, (str, bytes)) or not isinstance(token_ids, Sequence):
            raise TypeError("token_ids must be a sequence of integers")
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be boolean")

        pieces: list[str] = []
        byte_buffer = bytearray()

        def flush_bytes() -> None:
            if byte_buffer:
                pieces.append(bytes(byte_buffer).decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for index, value in enumerate(token_ids):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"token_ids[{index}] must be an integer")
            if not 0 <= value < self.vocab_size:
                raise ValueError(f"token_ids[{index}] is outside the vocabulary")
            if value < 256:
                byte_buffer.append(value)
                continue
            flush_bytes()
            if not skip_special_tokens:
                pieces.append(SPECIAL_ID_TO_TEXT[value])
        flush_bytes()
        return "".join(pieces)


__all__ = [
    "ByteConversationTokenizer",
    "FORMAT",
    "IGNORE_INDEX",
    "ROLE_TOKEN_IDS",
    "SPECIAL_TOKEN_IDS",
]
