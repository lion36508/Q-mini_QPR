# SPDX-License-Identifier: Apache-2.0
"""Strict, exact-verified ALU traces for Stage-2 cognitive supervision."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from typing import Any, Mapping, Optional, Sequence

from qz1.scratchpad import (
    ALU_OPCODES,
    ALUInstruction,
    ALUOp,
    ExactScratchpad,
    RegisterRef,
    opcode_arity,
)


IGNORE_INDEX = -100
_ALLOWED_TRACE_OPS = frozenset(ALU_OPCODES) - {ALUOp.SET.value}


def parse_exact_value(value: object):
    """Parse JSON integers, booleans, or canonical rational records; reject floats."""
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        raise TypeError("exact ALU trace values cannot be floats")
    if isinstance(value, dict) and set(value) == {"numerator", "denominator"}:
        numerator, denominator = value["numerator"], value["denominator"]
        if isinstance(numerator, bool) or not isinstance(numerator, int):
            raise TypeError("rational numerator must be an integer")
        if isinstance(denominator, bool) or not isinstance(denominator, int):
            raise TypeError("rational denominator must be an integer")
        if denominator == 0:
            raise ValueError("rational denominator cannot be zero")
        return Fraction(numerator, denominator)
    raise TypeError("exact value must be an integer, boolean, or {numerator, denominator}")


def _same_exact(left, right) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return Fraction(left) == Fraction(right)


def _oracle_execute(opcode: str, left, right):
    """Independent Python int/Fraction oracle for the closed arithmetic op set."""
    if opcode == "COPY":
        return left
    if opcode in ("ADD", "SUB", "MUL", "DIV"):
        a = Fraction(left)
        b = Fraction(right)
        if opcode == "ADD":
            return a + b
        if opcode == "SUB":
            return a - b
        if opcode == "MUL":
            return a * b
        if b == 0:
            raise ZeroDivisionError("DIV divisor is zero")
        return a / b
    if opcode in ("IDIV", "MOD"):
        if type(left) is not int or type(right) is not int:
            raise TypeError(f"{opcode} requires integer operands")
        if right == 0:
            raise ZeroDivisionError(f"{opcode} divisor is zero")
        return left // right if opcode == "IDIV" else left % right
    if opcode == "POW":
        if type(right) is not int or abs(right) > 64:
            raise ValueError("POW exponent is outside the verified trace limit")
        base = Fraction(left)
        if base == 0 and right < 0:
            raise ZeroDivisionError("zero cannot have a negative exponent")
        return base ** right
    if opcode == "SQRT":
        number = Fraction(left)
        if number < 0:
            raise ValueError("SQRT requires non-negative input")
        numerator = math.isqrt(number.numerator)
        denominator = math.isqrt(number.denominator)
        if numerator * numerator != number.numerator or denominator * denominator != number.denominator:
            raise ValueError("SQRT has no exact rational result")
        return Fraction(numerator, denominator)
    if opcode == "EQ":
        if isinstance(left, bool) != isinstance(right, bool):
            return False
        return left is right if isinstance(left, bool) else Fraction(left) == Fraction(right)
    if opcode in ("LT", "LE", "GT", "GE"):
        a, b = Fraction(left), Fraction(right)
        return {"LT": a < b, "LE": a <= b, "GT": a > b, "GE": a >= b}[opcode]
    if opcode in ("AND", "OR", "XOR"):
        if type(left) is not bool or type(right) is not bool:
            raise TypeError(f"{opcode} requires boolean operands")
        if opcode == "AND":
            return left and right
        if opcode == "OR":
            return left or right
        return left ^ right
    if opcode == "NOT":
        if type(left) is not bool:
            raise TypeError("NOT requires a boolean operand")
        return not left
    raise ValueError(f"unsupported supervised ALU opcode: {opcode}")


@dataclass(frozen=True)
class VerifiedALUEvent:
    position: int
    opcode: str
    opcode_id: int
    src1: int
    src2: Optional[int]
    dst: int
    result: int | Fraction | bool


@dataclass(frozen=True)
class VerifiedCognitiveTrace:
    input_ids: tuple[int, ...]
    language_labels: tuple[int, ...]
    action_targets: tuple[int, ...]
    opcode_targets: tuple[int, ...]
    src1_targets: tuple[int, ...]
    src2_targets: tuple[int, ...]
    dst_targets: tuple[int, ...]
    alu_events: tuple[VerifiedALUEvent, ...]
    fingerprint: str


def verify_cognitive_trace_record(
    record: Mapping[str, Any],
    *,
    vocab_size: int = 272,
    register_count: int = 32,
    max_tokens: int = 32_768,
    max_integer_bits: int = 4096,
) -> VerifiedCognitiveTrace:
    """Validate alignment and independently execute every labelled ALU command.

    Record schema:
      input_ids: token IDs already produced by ByteConversationTokenizer
      language_labels: optional shifted-loss-compatible labels
      initial_registers: optional list of exact values/null
      actions: sorted list of THINK/EMIT or CALL_ALU records
    A CALL_ALU record includes position/opcode/src1/src2/dst/expected_result.
    No model-produced confidence or predicted ALU output is used as a verifier.
    """
    if not isinstance(record, Mapping) or set(record) - {
        "input_ids", "language_labels", "initial_registers", "actions"
    }:
        raise ValueError("trace record contains missing or unknown top-level fields")
    ids = record.get("input_ids")
    if not isinstance(ids, list) or not 2 <= len(ids) <= max_tokens:
        raise ValueError("input_ids must be a list within the configured token limit")
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < vocab_size for v in ids):
        raise ValueError("input_ids contains an invalid token ID")

    labels = record.get("language_labels", [IGNORE_INDEX] * len(ids))
    if not isinstance(labels, list) or len(labels) != len(ids):
        raise ValueError("language_labels must match input_ids length")
    if any(
        isinstance(v, bool) or not isinstance(v, int)
        or (v != IGNORE_INDEX and not 0 <= v < vocab_size)
        for v in labels
    ):
        raise ValueError("language_labels contains an invalid target")

    initial = record.get("initial_registers", [])
    if not isinstance(initial, list) or len(initial) > register_count:
        raise ValueError("initial_registers must fit the configured register count")
    parsed_initial = [parse_exact_value(v) if v is not None else None for v in initial]
    registers: list[object | None] = parsed_initial + [None] * (register_count - len(parsed_initial))
    scratchpad = ExactScratchpad(
        register_count=register_count,
        max_integer_bits=max_integer_bits,
        max_program_steps=256,
    )
    for index, value in enumerate(parsed_initial):
        if value is not None:
            scratchpad.execute(ALUInstruction(
                opcode=ALUOp.SET, src1=value, dst=RegisterRef(index)
            ))

    actions = record.get("actions")
    if not isinstance(actions, list) or not actions:
        raise ValueError("actions must be a non-empty list of token-aligned trace labels")
    action_targets = [IGNORE_INDEX] * len(ids)
    opcode_targets = [IGNORE_INDEX] * len(ids)
    src1_targets = [IGNORE_INDEX] * len(ids)
    src2_targets = [IGNORE_INDEX] * len(ids)
    dst_targets = [IGNORE_INDEX] * len(ids)
    events: list[VerifiedALUEvent] = []
    previous_position = -1

    for index, item in enumerate(actions):
        if not isinstance(item, dict):
            raise TypeError(f"actions[{index}] must be an object")
        action = item.get("action")
        position = item.get("position")
        if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(ids):
            raise ValueError(f"actions[{index}] has an invalid token position")
        if position <= previous_position:
            raise ValueError("action positions must be unique and strictly increasing")
        previous_position = position
        action_map = {
            "THINK": 0,
            "CALL_ALU": 1,
            "EMIT": 2,
        }
        if action not in action_map:
            raise ValueError(f"actions[{index}] has an unsupported action")
        action_targets[position] = action_map[action]
        if action == "CALL_ALU" and position >= len(ids) - 1:
            raise ValueError(
                "CALL_ALU must be followed by at least one token so its verified result can be teacher-forced"
            )
        if action != "CALL_ALU":
            if set(item) != {"position", "action"}:
                raise ValueError("THINK/EMIT entries may contain only position and action")
            continue

        required = {"position", "action", "opcode", "src1", "src2", "dst", "expected_result"}
        if set(item) != required:
            raise ValueError("CALL_ALU entry requires opcode, src1, src2, dst and expected_result")
        opcode = item["opcode"]
        if not isinstance(opcode, str) or opcode not in _ALLOWED_TRACE_OPS:
            raise ValueError("CALL_ALU opcode is not in the supervised closed opcode set")
        arity = opcode_arity(opcode)
        src1, src2, dst = item["src1"], item["src2"], item["dst"]
        for field, value in (("src1", src1), ("dst", dst)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < register_count:
                raise ValueError(f"CALL_ALU {field} must be a valid register index")
        if arity == 1:
            if src2 is not None:
                raise ValueError(f"{opcode} is unary and src2 must be null")
        elif isinstance(src2, bool) or not isinstance(src2, int) or not 0 <= src2 < register_count:
            raise ValueError(f"{opcode} requires a valid src2 register")

        left = registers[src1]
        right = registers[src2] if src2 is not None else None
        if left is None or (src2 is not None and right is None):
            raise ValueError("CALL_ALU reads an uninitialized register")
        expected = parse_exact_value(item["expected_result"])
        oracle_value = _oracle_execute(opcode, left, right)
        instruction = ALUInstruction(
            opcode=ALUOp(opcode),
            src1=RegisterRef(src1),
            src2=RegisterRef(src2) if src2 is not None else None,
            dst=RegisterRef(dst),
        )
        executed = scratchpad.execute(instruction).value
        if not _same_exact(oracle_value, executed):
            raise RuntimeError("independent Python oracle disagrees with ExactScratchpad")
        if not _same_exact(executed, expected):
            raise ValueError(
                f"ALU trace result mismatch at position {position}: "
                f"expected {expected!r}, exact execution produced {executed!r}"
            )
        registers[dst] = executed

        opcode_targets[position] = ALU_OPCODES.index(opcode)
        src1_targets[position] = src1
        src2_targets[position] = src2 if src2 is not None else IGNORE_INDEX
        dst_targets[position] = dst
        events.append(VerifiedALUEvent(
            position, opcode, ALU_OPCODES.index(opcode),
            src1, src2, dst, executed,
        ))

    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return VerifiedCognitiveTrace(
        tuple(ids), tuple(labels), tuple(action_targets), tuple(opcode_targets),
        tuple(src1_targets), tuple(src2_targets), tuple(dst_targets),
        tuple(events), fingerprint,
    )


def read_verified_cognitive_jsonl(
    path: str,
    *,
    vocab_size: int = 272,
    register_count: int = 32,
    max_tokens: int = 32_768,
):
    """Yield only independently verified Stage-2 records, with line diagnostics."""
    from pathlib import Path

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number}: invalid JSON") from exc
            try:
                yield verify_cognitive_trace_record(
                    record, vocab_size=vocab_size,
                    register_count=register_count, max_tokens=max_tokens,
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(f"{source}:{line_number}: {exc}") from exc


__all__ = [
    "IGNORE_INDEX",
    "VerifiedALUEvent",
    "VerifiedCognitiveTrace",
    "parse_exact_value",
    "read_verified_cognitive_jsonl",
    "verify_cognitive_trace_record",
]
