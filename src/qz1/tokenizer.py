# SPDX-License-Identifier: Apache-2.0
"""Optional Hugging Face Tokenizers-backed byte-level BPE for Q-Mini-LDL."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from typing import Iterable, Optional, Sequence


PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
MIN_BYTE_LEVEL_VOCAB_SIZE = 256 + len(SPECIAL_TOKENS)


def _tokenizers_imports():
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ModuleNotFoundError as exc:
        if exc.name == "tokenizers":
            raise ImportError(
                "Q-Mini-LDL byte-level BPE requires the optional extra: "
                "python -m pip install '.[tokenizers]'"
            ) from exc
        raise
    return Tokenizer, decoders, models, pre_tokenizers, trainers


class QMiniLDLTokenizer:
    """Trainable byte-level BPE tokenizer with stable special-token IDs.

    No pretrained vocabulary or remote service is used. The actual vocabulary
    size is available after training and must be used in QMiniLDLV4Config.
    """

    def __init__(
        self,
        vocab_size: int = 16_384,
        *,
        min_frequency: int = 2,
        _backend=None,
    ) -> None:
        for value, name in ((vocab_size, "vocab_size"), (min_frequency, "min_frequency")):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if vocab_size < MIN_BYTE_LEVEL_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be at least {MIN_BYTE_LEVEL_VOCAB_SIZE} "
                "for 256 byte symbols and four special tokens"
            )
        self.target_vocab_size = vocab_size
        self.min_frequency = min_frequency
        if _backend is None:
            Tokenizer, decoders, models, pre_tokenizers, _ = _tokenizers_imports()
            backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
            backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            backend.decoder = decoders.ByteLevel()
            self._backend = backend
        else:
            self._backend = _backend

    @property
    def vocab_size(self) -> int:
        return int(self._backend.get_vocab_size(with_added_tokens=True))

    @property
    def pad_token_id(self) -> int:
        return self._require_token_id(PAD_TOKEN)

    @property
    def bos_token_id(self) -> int:
        return self._require_token_id(BOS_TOKEN)

    @property
    def eos_token_id(self) -> int:
        return self._require_token_id(EOS_TOKEN)

    @property
    def unk_token_id(self) -> int:
        return self._require_token_id(UNK_TOKEN)

    @property
    def special_token_ids(self) -> dict[str, int]:
        return {token: self._require_token_id(token) for token in SPECIAL_TOKENS}

    def _require_token_id(self, token: str) -> int:
        token_id = self._backend.token_to_id(token)
        if token_id is None:
            raise RuntimeError(
                f"tokenizer has not been trained with required special token {token}"
            )
        return int(token_id)

    @property
    def fingerprint(self) -> str:
        serialized = self._backend.to_str()
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def train_from_iterator(
        self,
        iterator: Iterable[str],
        *,
        length: Optional[int] = None,
        show_progress: bool = False,
    ) -> int:
        if isinstance(iterator, (str, bytes)):
            raise TypeError("iterator must yield text strings, not one string")
        if length is not None and (
            isinstance(length, bool) or not isinstance(length, int) or length < 0
        ):
            raise ValueError("length must be a non-negative integer or None")
        if not isinstance(show_progress, bool):
            raise TypeError("show_progress must be boolean")

        Tokenizer, decoders, models, pre_tokenizers, trainers = _tokenizers_imports()
        del Tokenizer, decoders, models  # The existing backend is retained.
        trainer = trainers.BpeTrainer(
            vocab_size=self.target_vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=show_progress,
        )

        observed = 0

        def checked_iterator():
            nonlocal observed
            for text in iterator:
                if not isinstance(text, str):
                    raise TypeError("tokenizer training iterator must yield strings")
                observed += 1
                yield text
            if observed == 0:
                raise ValueError("tokenizer training corpus is empty")

        self._backend.train_from_iterator(
            checked_iterator(),
            trainer=trainer,
            length=length,
        )
        if self.vocab_size < MIN_BYTE_LEVEL_VOCAB_SIZE:
            raise RuntimeError("trained tokenizer is missing byte alphabet or special tokens")
        for token in SPECIAL_TOKENS:
            self._require_token_id(token)
        return self.vocab_size

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not isinstance(add_bos, bool) or not isinstance(add_eos, bool):
            raise TypeError("add_bos and add_eos must be booleans")
        ids = list(self._backend.encode(text, add_special_tokens=False).ids)
        if add_bos:
            ids.insert(0, self.bos_token_id)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[list[int]]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings")
        return [
            self.encode(text, add_bos=add_bos, add_eos=add_eos)
            for text in texts
        ]

    def decode(
        self,
        ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
            raise TypeError("ids must be a sequence of integer token IDs")
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be boolean")
        values = []
        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("token IDs must be integers")
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"token ID {token_id} is outside vocabulary")
            values.append(token_id)
        return self._backend.decode(values, skip_special_tokens=skip_special_tokens)

    def save(self, path: os.PathLike[str] | str) -> str:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self._backend.to_str().encode("utf-8")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, destination)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def load(cls, path: os.PathLike[str] | str) -> "QMiniLDLTokenizer":
        Tokenizer, _, _, _, _ = _tokenizers_imports()
        backend = Tokenizer.from_file(str(path))
        result = cls(vocab_size=max(MIN_BYTE_LEVEL_VOCAB_SIZE, backend.get_vocab_size()),
                     _backend=backend)
        for token in SPECIAL_TOKENS:
            result._require_token_id(token)
        return result

    def assert_vocab_size(self, expected: int) -> None:
        if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
            raise ValueError("expected must be a positive integer")
        if self.vocab_size != expected:
            raise ValueError(
                f"tokenizer vocabulary is {self.vocab_size}, but model config expects {expected}"
            )


__all__ = [
    "QMiniLDLTokenizer",
    "PAD_TOKEN",
    "BOS_TOKEN",
    "EOS_TOKEN",
    "UNK_TOKEN",
    "SPECIAL_TOKENS",
]
