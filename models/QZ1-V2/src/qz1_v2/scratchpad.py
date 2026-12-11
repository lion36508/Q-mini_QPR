# SPDX-License-Identifier: Apache-2.0
"""Deterministic exact-arithmetic scratchpad for the independent QZ1 V2 model track.

The ALU accepts a closed instruction set. It never evaluates Python source,
shell commands, expressions, or dynamically imported operations.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Optional, Sequence, Union


class ALUError(Exception):
    """Base class for deterministic ALU failures."""


class InvalidInstructionError(ALUError):
    """An instruction has an invalid opcode or operand shape."""


class UninitializedRegisterError(ALUError):
    """An instruction attempted to read an uninitialized register."""


class DivisionByZeroError(ALUError):
    """An exact division or integer division used a zero divisor."""


class InexactOperationError(ALUError):
    """An operation cannot produce an exact result in the supported domain."""


class ResourceLimitError(ALUError):
    """An operation exceeded the configured integer or program-size bound."""


class ALUOp(str, Enum):
    SET = "SET"
    COPY = "COPY"
    ADD = "ADD"
    SUB = "SUB"
    MUL = "MUL"
    DIV = "DIV"
    IDIV = "IDIV"
    MOD = "MOD"
    POW = "POW"
    SQRT = "SQRT"
    EQ = "EQ"
    LT = "LT"
    LE = "LE"
    GT = "GT"
    GE = "GE"
    AND = "AND"
    OR = "OR"
    NOT = "NOT"
    XOR = "XOR"


ALU_OPCODES = tuple(operation.value for operation in ALUOp)
_BINARY_OPS = frozenset({
    ALUOp.ADD, ALUOp.SUB, ALUOp.MUL, ALUOp.DIV, ALUOp.IDIV, ALUOp.MOD,
    ALUOp.POW, ALUOp.EQ, ALUOp.LT, ALUOp.LE, ALUOp.GT, ALUOp.GE,
    ALUOp.AND, ALUOp.OR, ALUOp.XOR,
})
_UNARY_OPS = frozenset({ALUOp.COPY, ALUOp.SQRT, ALUOp.NOT})
_ONE_SOURCE_OPS = _UNARY_OPS | {ALUOp.SET}


@dataclass(frozen=True)
class RegisterRef:
    """Typed register address. Valid indices are checked by the scratchpad."""

    index: int

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise TypeError("register index must be an integer")
        if self.index < 0:
            raise ValueError("register index cannot be negative")

    @property
    def name(self) -> str:
        return f"R{self.index}"


ExactValue = Union[int, Fraction, bool]
Operand = Union[RegisterRef, int, Fraction, bool]


@dataclass(frozen=True)
class ALUInstruction:
    """Single typed ALU instruction with explicit source and destination."""

    opcode: Union[ALUOp, str]
    src1: Operand
    dst: RegisterRef
    src2: Optional[Operand] = None


@dataclass(frozen=True)
class ExecutionResult:
    opcode: str
    destination: str
    value: ExactValue
    version: int


@dataclass(frozen=True)
class ScratchpadSnapshot:
    registers: tuple[Optional[ExactValue], ...]
    version: int

    def read(self, register: RegisterRef) -> ExactValue:
        if register.index >= len(self.registers):
            raise IndexError("register index is outside this scratchpad")
        value = self.registers[register.index]
        if value is None:
            raise UninitializedRegisterError(f"{register.name} is uninitialized")
        return value


def opcode_arity(opcode: Union[ALUOp, str]) -> int:
    try:
        operation = opcode if isinstance(opcode, ALUOp) else ALUOp(opcode)
    except (TypeError, ValueError) as exc:
        raise InvalidInstructionError(f"unsupported ALU opcode: {opcode!r}") from exc
    if operation in _ONE_SOURCE_OPS:
        return 1
    if operation in _BINARY_OPS:
        return 2
    raise InvalidInstructionError(f"unsupported ALU opcode: {operation.value}")


def _canonical(value: ExactValue) -> ExactValue:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else value
    raise TypeError("scratchpad values must be int, Fraction, or bool; floats are forbidden")


def _as_fraction(value: ExactValue, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{name} must be an exact numeric value, not bool")
    return value if isinstance(value, Fraction) else Fraction(value, 1)


def _require_integer(value: ExactValue, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


class ExactScratchpad:
    """Atomic register file with exact rational arithmetic and bounded growth.

    Programs run against a private register snapshot. A failure leaves the
    externally visible register file and version unchanged. A successful
    program commits once, so readers never observe a partially executed trace.
    """

    def __init__(
        self,
        register_count: int = 32,
        *,
        max_integer_bits: int = 4096,
        max_program_steps: int = 256,
    ) -> None:
        for value, name in (
            (register_count, "register_count"),
            (max_integer_bits, "max_integer_bits"),
            (max_program_steps, "max_program_steps"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        self.register_count = register_count
        self.max_integer_bits = max_integer_bits
        self.max_program_steps = max_program_steps
        self._registers: list[Optional[ExactValue]] = [None] * register_count
        self._version = 0
        self._lock = threading.RLock()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def snapshot(self) -> ScratchpadSnapshot:
        with self._lock:
            return ScratchpadSnapshot(tuple(self._registers), self._version)

    def read(self, register: RegisterRef) -> ExactValue:
        with self._lock:
            self._validate_register(register)
            value = self._registers[register.index]
            if value is None:
                raise UninitializedRegisterError(f"{register.name} is uninitialized")
            return value

    def execute(self, instruction: ALUInstruction) -> ExecutionResult:
        return self.execute_program((instruction,))[0]

    def execute_program(
        self, instructions: Sequence[ALUInstruction]
    ) -> tuple[ExecutionResult, ...]:
        if isinstance(instructions, (str, bytes)) or not isinstance(instructions, Sequence):
            raise TypeError("instructions must be a sequence of ALUInstruction objects")
        if len(instructions) > self.max_program_steps:
            raise ResourceLimitError(
                f"program has {len(instructions)} steps; limit is {self.max_program_steps}"
            )
        if not instructions:
            return ()

        with self._lock:
            working = list(self._registers)
            pending: list[tuple[str, RegisterRef, ExactValue]] = []
            for instruction in instructions:
                if not isinstance(instruction, ALUInstruction):
                    raise TypeError("every program entry must be an ALUInstruction")
                result = self._evaluate(instruction, working)
                opcode, destination, value = result
                working[destination.index] = value
                pending.append((opcode, destination, value))

            # Commit only after every instruction has succeeded.
            self._registers = working
            self._version += 1
            committed_version = self._version
            return tuple(
                ExecutionResult(opcode, destination.name, value, committed_version)
                for opcode, destination, value in pending
            )

    def state_dict(self) -> dict[str, object]:
        """Return a strict, exact snapshot suitable for checkpoint extra state."""
        with self._lock:
            return {
                "format": "qz1-v2-exact-scratchpad-v1",
                "register_count": self.register_count,
                "max_integer_bits": self.max_integer_bits,
                "max_program_steps": self.max_program_steps,
                "version": self._version,
                "registers": [
                    {"kind": "none"}
                    if value is None else
                    {"kind": "bool", "value": value}
                    if isinstance(value, bool) else
                    {"kind": "int", "value": value}
                    if isinstance(value, int) else
                    {
                        "kind": "fraction",
                        "numerator": value.numerator,
                        "denominator": value.denominator,
                    }
                    for value in self._registers
                ],
            }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Atomically restore an exact register snapshot with matching limits."""
        required = {
            "format", "register_count", "max_integer_bits",
            "max_program_steps", "version", "registers",
        }
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("scratchpad state has an invalid schema")
        if state["format"] != "qz1-v2-exact-scratchpad-v1":
            raise ValueError("unsupported scratchpad state format")
        for name, current in (
            ("register_count", self.register_count),
            ("max_integer_bits", self.max_integer_bits),
            ("max_program_steps", self.max_program_steps),
        ):
            value = state[name]
            if isinstance(value, bool) or not isinstance(value, int) or value != current:
                raise ValueError(f"scratchpad {name} does not match this runtime")
        version = state["version"]
        registers = state["registers"]
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError("scratchpad version must be a non-negative integer")
        if not isinstance(registers, (tuple, list)) or len(registers) != self.register_count:
            raise ValueError("scratchpad registers do not match register_count")

        staged: list[Optional[ExactValue]] = []
        for index, record in enumerate(registers):
            if not isinstance(record, dict) or "kind" not in record:
                raise TypeError(f"scratchpad register {index} has an invalid record")
            kind = record["kind"]
            if kind == "none" and set(record) == {"kind"}:
                staged.append(None)
            elif kind == "bool" and set(record) == {"kind", "value"} and isinstance(record["value"], bool):
                staged.append(record["value"])
            elif kind == "int" and set(record) == {"kind", "value"}:
                value = record["value"]
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"scratchpad register {index} is not an integer")
                self._check_size(value)
                staged.append(value)
            elif kind == "fraction" and set(record) == {"kind", "numerator", "denominator"}:
                numerator, denominator = record["numerator"], record["denominator"]
                if (
                    isinstance(numerator, bool) or not isinstance(numerator, int)
                    or isinstance(denominator, bool) or not isinstance(denominator, int)
                    or denominator <= 0
                ):
                    raise ValueError(f"scratchpad register {index} has an invalid fraction")
                value = Fraction(numerator, denominator)
                self._check_size(value)
                staged.append(_canonical(value))
            else:
                raise ValueError(f"scratchpad register {index} has an unsupported record")
        with self._lock:
            self._registers = staged
            self._version = version

    def _validate_register(self, register: RegisterRef) -> None:
        if not isinstance(register, RegisterRef):
            raise TypeError("register operands must use RegisterRef")
        if register.index >= self.register_count:
            raise IndexError(
                f"{register.name} is outside R0..R{self.register_count - 1}"
            )

    def _resolve(self, operand: Operand, registers: list[Optional[ExactValue]]) -> ExactValue:
        if isinstance(operand, RegisterRef):
            self._validate_register(operand)
            value = registers[operand.index]
            if value is None:
                raise UninitializedRegisterError(f"{operand.name} is uninitialized")
            return value
        if isinstance(operand, bool):
            return operand
        if isinstance(operand, int):
            value: ExactValue = operand
        elif isinstance(operand, Fraction):
            value = _canonical(operand)
        else:
            raise TypeError("operands must be RegisterRef, int, Fraction, or bool")
        self._check_size(value)
        return value

    def _check_size(self, value: ExactValue) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int):
            if abs(value).bit_length() > self.max_integer_bits:
                raise ResourceLimitError("integer result exceeds max_integer_bits")
            return
        if isinstance(value, Fraction):
            if max(
                abs(value.numerator).bit_length(),
                value.denominator.bit_length(),
            ) > self.max_integer_bits:
                raise ResourceLimitError("rational result exceeds max_integer_bits")
            return
        raise TypeError("unsupported scratchpad value type")

    def _evaluate(
        self,
        instruction: ALUInstruction,
        registers: list[Optional[ExactValue]],
    ) -> tuple[str, RegisterRef, ExactValue]:
        try:
            operation = (
                instruction.opcode
                if isinstance(instruction.opcode, ALUOp)
                else ALUOp(instruction.opcode)
            )
        except (TypeError, ValueError) as exc:
            raise InvalidInstructionError(
                f"unsupported ALU opcode: {instruction.opcode!r}"
            ) from exc

        self._validate_register(instruction.dst)
        arity = opcode_arity(operation)
        if arity == 1 and instruction.src2 is not None:
            raise InvalidInstructionError(f"{operation.value} accepts one source")
        if arity == 2 and instruction.src2 is None:
            raise InvalidInstructionError(f"{operation.value} requires two sources")

        left = self._resolve(instruction.src1, registers)
        right = (
            self._resolve(instruction.src2, registers)
            if instruction.src2 is not None
            else None
        )

        if operation in (ALUOp.SET, ALUOp.COPY):
            if operation is ALUOp.COPY and not isinstance(instruction.src1, RegisterRef):
                raise InvalidInstructionError("COPY source must be a register")
            result = left
        elif operation is ALUOp.ADD:
            result = _as_fraction(left, "src1") + _as_fraction(right, "src2")
        elif operation is ALUOp.SUB:
            result = _as_fraction(left, "src1") - _as_fraction(right, "src2")
        elif operation is ALUOp.MUL:
            result = _as_fraction(left, "src1") * _as_fraction(right, "src2")
        elif operation is ALUOp.DIV:
            divisor = _as_fraction(right, "src2")
            if divisor == 0:
                raise DivisionByZeroError("DIV divisor is zero")
            result = _as_fraction(left, "src1") / divisor
        elif operation is ALUOp.IDIV:
            divisor = _require_integer(right, "src2")
            if divisor == 0:
                raise DivisionByZeroError("IDIV divisor is zero")
            result = _require_integer(left, "src1") // divisor
        elif operation is ALUOp.MOD:
            divisor = _require_integer(right, "src2")
            if divisor == 0:
                raise DivisionByZeroError("MOD divisor is zero")
            result = _require_integer(left, "src1") % divisor
        elif operation is ALUOp.POW:
            exponent = _require_integer(right, "src2")
            base = _as_fraction(left, "src1")
            if abs(exponent) > self.max_integer_bits:
                raise ResourceLimitError("POW exponent exceeds configured limit")
            if exponent < 0 and base == 0:
                raise DivisionByZeroError("zero cannot be raised to a negative power")
            if exponent and max(
                abs(base.numerator).bit_length(), base.denominator.bit_length()
            ) * abs(exponent) > self.max_integer_bits + 1:
                raise ResourceLimitError("POW estimated result exceeds max_integer_bits")
            result = base ** exponent
        elif operation is ALUOp.SQRT:
            number = _as_fraction(left, "src1")
            if number < 0:
                raise ValueError("SQRT requires a non-negative value")
            numerator_root = math.isqrt(number.numerator)
            denominator_root = math.isqrt(number.denominator)
            if (
                numerator_root * numerator_root != number.numerator
                or denominator_root * denominator_root != number.denominator
            ):
                raise InexactOperationError(
                    "SQRT is exact-only; the rational input has no rational square root"
                )
            result = Fraction(numerator_root, denominator_root)
        elif operation is ALUOp.EQ:
            if isinstance(left, bool) != isinstance(right, bool):
                result = False
            elif isinstance(left, bool):
                result = left is right
            else:
                result = _as_fraction(left, "src1") == _as_fraction(right, "src2")
        elif operation in (ALUOp.LT, ALUOp.LE, ALUOp.GT, ALUOp.GE):
            a = _as_fraction(left, "src1")
            b = _as_fraction(right, "src2")
            if operation is ALUOp.LT:
                result = a < b
            elif operation is ALUOp.LE:
                result = a <= b
            elif operation is ALUOp.GT:
                result = a > b
            else:
                result = a >= b
        elif operation in (ALUOp.AND, ALUOp.OR, ALUOp.XOR):
            if type(left) is not bool or type(right) is not bool:
                raise TypeError(f"{operation.value} requires boolean operands")
            if operation is ALUOp.AND:
                result = left and right
            elif operation is ALUOp.OR:
                result = left or right
            else:
                result = left ^ right
        elif operation is ALUOp.NOT:
            if type(left) is not bool:
                raise TypeError("NOT requires a boolean operand")
            result = not left
        else:
            raise InvalidInstructionError(f"unimplemented opcode: {operation.value}")

        canonical = _canonical(result)
        self._check_size(canonical)
        return operation.value, instruction.dst, canonical
