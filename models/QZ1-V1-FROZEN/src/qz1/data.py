# SPDX-License-Identifier: Apache-2.0
"""Indexed JSONL dataset and collator for Q-Mini-LDL supervised execution traces."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .cognitive_training import CognitiveTargets
from .scratchpad import ALU_OPCODES, ALUOp, opcode_arity


IGNORE_INDEX = -100
ACTION_THINK = 0
ACTION_CALL_ALU = 1
ACTION_EMIT = 2
_VALID_ACTIONS = {ACTION_THINK, ACTION_CALL_ALU, ACTION_EMIT}


def _require_int_list(value: Any, name: str, length: Optional[int] = None) -> list[int]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a JSON array of integers")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} length must match input_ids length")
    result = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"{name}[{index}] must be an integer")
        result.append(item)
    return result


def _check_optional_numeric_list(
    value: Any,
    name: str,
    length: int,
    *,
    bounded_unit: bool = False,
) -> list[Optional[float]]:
    if value is None:
        return [None] * length
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must be an array matching input_ids length")
    result: list[Optional[float]] = []
    for index, item in enumerate(value):
        if item is None:
            result.append(None)
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{name}[{index}] must be numeric or null")
        try:
            value_float = float(item)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{name}[{index}] is outside the supported numeric range") from exc
        if not math.isfinite(value_float):
            raise ValueError(f"{name}[{index}] must be finite")
        if value_float < 0.0 or (bounded_unit and value_float > 1.0):
            expected = "[0, 1]" if bounded_unit else "non-negative"
            raise ValueError(f"{name}[{index}] must be {expected}")
        result.append(value_float)
    return result


class QMiniLDLTraceDataset(Dataset):
    """Validate and index pre-tokenized, token-aligned cognitive traces.

    Each non-empty JSONL row has:
      input_ids: [int, ...], with at least two tokens
      actions: [0=THINK, 1=CALL_ALU, 2=EMIT or -100, ...]
      optional labels: token IDs or -100
      optional opcodes/src1/src2/dst: integer IDs, with -100 when unsupervised
      optional uncertainty/residual: number or null at each position

    CALL_ALU positions must carry a valid opcode, src1, dst, and src2 when the
    opcode is binary. Other action types cannot carry ALU operand targets.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        path: os.PathLike[str] | str,
        *,
        vocab_size: int,
        register_count: int = 32,
        pad_token_id: int = 0,
        max_sequence_length: Optional[int] = None,
    ) -> None:
        for value, name in (
            (vocab_size, "vocab_size"),
            (register_count, "register_count"),
            (pad_token_id, "pad_token_id"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if vocab_size <= 0 or register_count < 2:
            raise ValueError("vocab_size must be positive and register_count at least 2")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id must be within the vocabulary")
        if max_sequence_length is not None and (
            isinstance(max_sequence_length, bool)
            or not isinstance(max_sequence_length, int)
            or max_sequence_length < 2
        ):
            raise ValueError("max_sequence_length must be at least 2 or None")

        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.vocab_size = vocab_size
        self.register_count = register_count
        self.pad_token_id = pad_token_id
        self.max_sequence_length = max_sequence_length
        self._offsets: list[int] = []
        stat_before = self.path.stat()
        self._source_stat = (stat_before.st_size, stat_before.st_mtime_ns)

        raw_digest = hashlib.sha256()
        with self.path.open("rb") as handle:
            while True:
                offset = handle.tell()
                raw = handle.readline()
                if not raw:
                    break
                raw_digest.update(raw)
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid JSONL record at byte offset {offset}") from exc
                self._validate_record(record, row=len(self._offsets))
                self._offsets.append(offset)

        stat_after = self.path.stat()
        if (stat_after.st_size, stat_after.st_mtime_ns) != self._source_stat:
            raise RuntimeError("trace dataset changed while it was being indexed")
        if not self._offsets:
            raise ValueError("trace dataset is empty")
        fingerprint_payload = {
            "schema_version": self.SCHEMA_VERSION,
            "raw_sha256": raw_digest.hexdigest(),
            "vocab_size": self.vocab_size,
            "register_count": self.register_count,
            "pad_token_id": self.pad_token_id,
            "max_sequence_length": self.max_sequence_length,
            "opcode_order": list(ALU_OPCODES),
        }
        self.fingerprint = hashlib.sha256(
            json.dumps(
                fingerprint_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

    def __len__(self) -> int:
        return len(self._offsets)

    def _validate_record(self, record: Any, *, row: int) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise TypeError(f"JSONL row {row} must be an object")
        if "input_ids" not in record or "actions" not in record:
            raise ValueError(f"JSONL row {row} requires input_ids and actions")

        input_ids = _require_int_list(record["input_ids"], "input_ids")
        if len(input_ids) < 2:
            raise ValueError(f"JSONL row {row} needs at least two tokens")
        if self.max_sequence_length is not None and len(input_ids) > self.max_sequence_length:
            raise ValueError(
                f"JSONL row {row} length {len(input_ids)} exceeds max_sequence_length "
                f"{self.max_sequence_length}; truncation is disabled to preserve trace alignment"
            )
        if any(token < 0 or token >= self.vocab_size for token in input_ids):
            raise ValueError(f"JSONL row {row} has an input token outside the vocabulary")

        labels = record.get("labels", input_ids)
        labels = _require_int_list(labels, "labels", len(input_ids))
        if any(label != IGNORE_INDEX and not 0 <= label < self.vocab_size for label in labels):
            raise ValueError(f"JSONL row {row} has a label outside the vocabulary")

        actions = _require_int_list(record["actions"], "actions", len(input_ids))
        if any(action not in _VALID_ACTIONS and action != IGNORE_INDEX for action in actions):
            raise ValueError(f"JSONL row {row} has an invalid action ID")
        if all(action == IGNORE_INDEX for action in actions):
            raise ValueError(f"JSONL row {row} has no supervised cognitive action")

        fields: dict[str, list[int]] = {}
        for name in ("opcodes", "src1", "src2", "dst"):
            values = _require_int_list(
                record.get(name, [IGNORE_INDEX] * len(input_ids)),
                name,
                len(input_ids),
            )
            fields[name] = values

        uncertainty = _check_optional_numeric_list(
            record.get("uncertainty"), "uncertainty", len(input_ids), bounded_unit=True
        )
        residual = _check_optional_numeric_list(
            record.get("residual"), "residual", len(input_ids)
        )

        for position, action in enumerate(actions):
            opcode = fields["opcodes"][position]
            src1 = fields["src1"][position]
            src2 = fields["src2"][position]
            dst = fields["dst"][position]
            if action != ACTION_CALL_ALU:
                if any(value != IGNORE_INDEX for value in (opcode, src1, src2, dst)):
                    raise ValueError(
                        f"JSONL row {row} position {position}: ALU targets require CALL_ALU"
                    )
                continue

            if not 0 <= opcode < len(ALU_OPCODES):
                raise ValueError(
                    f"JSONL row {row} position {position}: CALL_ALU requires a valid opcode"
                )
            for name, register in (("src1", src1), ("dst", dst)):
                if not 0 <= register < self.register_count:
                    raise ValueError(
                        f"JSONL row {row} position {position}: {name} is not a valid register"
                    )
            arity = opcode_arity(ALUOp(ALU_OPCODES[opcode]))
            if arity == 2:
                if not 0 <= src2 < self.register_count:
                    raise ValueError(
                        f"JSONL row {row} position {position}: binary opcode requires src2"
                    )
            elif src2 != IGNORE_INDEX:
                raise ValueError(
                    f"JSONL row {row} position {position}: unary opcode must not have src2"
                )

        return {
            "input_ids": input_ids,
            "labels": labels,
            "actions": actions,
            **fields,
            "uncertainty": uncertainty,
            "residual": residual,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("dataset index must be an integer")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        stat_now = self.path.stat()
        if (stat_now.st_size, stat_now.st_mtime_ns) != self._source_stat:
            raise RuntimeError("trace dataset changed after fingerprint creation; rebuild the dataset")
        with self.path.open("rb") as handle:
            handle.seek(self._offsets[index])
            record = json.loads(handle.readline())
        return self._validate_record(record, row=index)

    def collate_fn(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        """Right-pad variable-length examples and construct masked targets."""
        if not isinstance(examples, list) or not examples:
            raise ValueError("collate_fn requires a non-empty list of examples")
        lengths = [len(example["input_ids"]) for example in examples]
        max_length = max(lengths)
        batch_size = len(examples)

        def padded_int(name: str, pad_value: int) -> Tensor:
            result = torch.full(
                (batch_size, max_length), pad_value, dtype=torch.long
            )
            for row, example in enumerate(examples):
                values = example[name]
                result[row, :len(values)] = torch.tensor(values, dtype=torch.long)
            return result

        input_ids = padded_int("input_ids", self.pad_token_id)
        attention_mask = (
            torch.arange(max_length).unsqueeze(0)
            < torch.tensor(lengths, dtype=torch.long).unsqueeze(1)
        )
        labels = padded_int("labels", IGNORE_INDEX)
        actions = padded_int("actions", IGNORE_INDEX)
        opcodes = padded_int("opcodes", IGNORE_INDEX)
        src1 = padded_int("src1", IGNORE_INDEX)
        src2 = padded_int("src2", IGNORE_INDEX)
        dst = padded_int("dst", IGNORE_INDEX)

        def padded_float(name: str) -> tuple[Optional[Tensor], Optional[Tensor]]:
            supervised = any(
                value is not None
                for example in examples
                for value in example[name]
            )
            if not supervised:
                return None, None
            values = torch.zeros(batch_size, max_length, dtype=torch.float32)
            mask = torch.zeros(batch_size, max_length, dtype=torch.bool)
            for row, example in enumerate(examples):
                for column, value in enumerate(example[name]):
                    if value is not None:
                        values[row, column] = float(value)
                        mask[row, column] = True
            return values, mask

        uncertainty, uncertainty_mask = padded_float("uncertainty")
        residual, residual_mask = padded_float("residual")

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "cognitive_targets": CognitiveTargets(
                actions=actions,
                opcodes=opcodes,
                src1=src1,
                src2=src2,
                dst=dst,
                uncertainty=uncertainty,
                residual=residual,
                uncertainty_mask=uncertainty_mask,
                residual_mask=residual_mask,
            ),
        }


__all__ = [
    "QMiniLDLTraceDataset",
    "IGNORE_INDEX",
    "ACTION_THINK",
    "ACTION_CALL_ALU",
    "ACTION_EMIT",
]
