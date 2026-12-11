# SPDX-License-Identifier: Apache-2.0
"""Fail-closed arithmetic prompt parser compiled to the V2 exact typed scratchpad ALU.

Supported grammar is deliberately narrow: decimal integer/rational literals,
parentheses, unary +/- and binary +, -, *, /. A small set of unambiguous
English operator phrases is normalized to that grammar. No Python, shell,
eval, dynamic imports, or general natural-language execution is supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Union

from .scratchpad import (
    ALUInstruction,
    ALUOp,
    ExactScratchpad,
    ExecutionResult,
    RegisterRef,
    ResourceLimitError,
)

@dataclass(frozen=True)
class _Number:
    value: Fraction

@dataclass(frozen=True)
class _Unary:
    operator: str
    operand: "_Expression"

@dataclass(frozen=True)
class _Binary:
    operator: str
    left: "_Expression"
    right: "_Expression"

_Expression = Union[_Number, _Unary, _Binary]

@dataclass(frozen=True)
class ParsedArithmeticPrompt:
    """A fully parsed, bounded arithmetic expression; not executable source."""

    original: str
    normalized_expression: str
    _root: _Expression

@dataclass(frozen=True)
class ArithmeticPromptResult:
    """Exact result and typed ALU trace for one isolated prompt calculation."""

    original: str
    normalized_expression: str
    value: Union[int, Fraction]
    instructions: tuple[ALUInstruction, ...]
    trace: tuple[ExecutionResult, ...]


class ArithmeticPromptError(ValueError):
    """Prompt is outside the small, explicitly supported arithmetic grammar."""


_OPERATOR_PHRASES = (
    ("multiplied by", "*"),
    ("multiply by", "*"),
    ("divided by", "/"),
    ("divide by", "/"),
    ("plus", "+"),
    ("add", "+"),
    ("minus", "-"),
    ("subtract", "-"),
    ("times", "*"),
    ("over", "/"),
)
_PREFIXES = (
    "please calculate ",
    "please compute ",
    "what is ",
    "what's ",
    "calculate ",
    "compute ",
    "evaluate ",
    "solve ",
    "find ",
)
_TOKEN = re.compile(r"\s*(?:(?P<number>(?:\d+(?:\.\d*)?|\.\d+))|(?P<symbol>[()+\-*/]))")


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.position = 0

    def _peek(self, kind: str | None = None) -> bool:
        if self.position >= len(self.tokens):
            return False
        return kind is None or self.tokens[self.position][0] == kind

    def _take(self) -> tuple[str, str]:
        if not self._peek():
            raise ArithmeticPromptError("unexpected end of arithmetic expression")
        token = self.tokens[self.position]
        self.position += 1
        return token

    def parse(self) -> _Expression:
        expression = self._parse_expression()
        if self._peek():
            kind, value = self.tokens[self.position]
            raise ArithmeticPromptError(f"unexpected token {value!r} in arithmetic expression")
        return expression

    def _parse_expression(self) -> _Expression:
        node = self._parse_term()
        while self._peek("symbol") and self.tokens[self.position][1] in ("+", "-"):
            _, operator = self._take()
            node = _Binary(operator, node, self._parse_term())
        return node

    def _parse_term(self) -> _Expression:
        node = self._parse_unary()
        while self._peek("symbol") and self.tokens[self.position][1] in ("*", "/"):
            _, operator = self._take()
            node = _Binary(operator, node, self._parse_unary())
        return node

    def _parse_unary(self) -> _Expression:
        if self._peek("symbol") and self.tokens[self.position][1] in ("+", "-"):
            _, operator = self._take()
            return _Unary(operator, self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> _Expression:
        if self._peek("number"):
            _, text = self._take()
            try:
                return _Number(Fraction(text))
            except (ValueError, ZeroDivisionError) as exc:
                raise ArithmeticPromptError(f"invalid exact numeric literal {text!r}") from exc
        if self._peek("symbol") and self.tokens[self.position][1] == "(":
            self._take()
            node = self._parse_expression()
            if not (self._peek("symbol") and self.tokens[self.position][1] == ")"):
                raise ArithmeticPromptError("unclosed parenthesis in arithmetic expression")
            self._take()
            return node
        if self._peek("symbol") and self.tokens[self.position][1] == ")":
            raise ArithmeticPromptError("unexpected closing parenthesis")
        raise ArithmeticPromptError("expected a number or parenthesized expression")


def parse_arithmetic_prompt(
    prompt: str,
    *,
    max_chars: int = 512,
    max_tokens: int = 128,
    max_literal_digits: int = 128,
) -> ParsedArithmeticPrompt:
    """Parse a small arithmetic request; unsupported language fails closed.

    Examples: "What is 12 plus 5 times 2?", "compute (3/4) divided by 0.5".
    Numeric literals are exact: decimal strings become rational Fractions.
    """
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    for value, name in (
        (max_chars, "max_chars"),
        (max_tokens, "max_tokens"),
        (max_literal_digits, "max_literal_digits"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not prompt or len(prompt) > max_chars:
        raise ArithmeticPromptError(f"prompt must contain 1..{max_chars} characters")

    normalized = prompt.strip().lower()
    normalized = re.sub(r"[?!.]+$", "", normalized).strip()
    for prefix in _PREFIXES:
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):].strip()
            break

    for phrase, symbol in _OPERATOR_PHRASES:
        normalized = re.sub(
            rf"(?<![a-z0-9_]){re.escape(phrase)}(?![a-z0-9_])",
            f" {symbol} ",
            normalized,
        )

    tokens: list[tuple[str, str]] = []
    position = 0
    while position < len(normalized):
        match = _TOKEN.match(normalized, position)
        if match is None:
            remaining = normalized[position:].strip()
            if not remaining:
                break
            raise ArithmeticPromptError(
                f"unsupported text or symbol in arithmetic prompt: {remaining[:24]!r}"
            )
        number = match.group("number")
        symbol = match.group("symbol")
        if number is not None:
            digit_count = sum(character.isdigit() for character in number)
            if digit_count > max_literal_digits:
                raise ResourceLimitError("numeric literal exceeds max_literal_digits")
            tokens.append(("number", number))
        else:
            tokens.append(("symbol", symbol))
        if len(tokens) > max_tokens:
            raise ResourceLimitError("arithmetic expression exceeds max_tokens")
        position = match.end()

    if not tokens:
        raise ArithmeticPromptError("no arithmetic expression was found")
    root = _Parser(tokens).parse()
    return ParsedArithmeticPrompt(
        original=prompt,
        normalized_expression=normalized,
        _root=root,
    )


def execute_arithmetic_prompt(
    prompt: str | ParsedArithmeticPrompt,
    *,
    register_count: int = 32,
    max_integer_bits: int = 4096,
    max_program_steps: int = 256,
    max_chars: int = 512,
    max_tokens: int = 128,
    max_literal_digits: int = 128,
) -> ArithmeticPromptResult:
    """Compile the parsed tree into typed instructions and run an isolated ALU.

    Intermediate registers are reused after each binary operation. The
    caller's persistent runtime scratchpad is never mutated.
    """
    parsed = (
        prompt if isinstance(prompt, ParsedArithmeticPrompt)
        else parse_arithmetic_prompt(
            prompt,
            max_chars=max_chars,
            max_tokens=max_tokens,
            max_literal_digits=max_literal_digits,
        )
    )
    scratchpad = ExactScratchpad(
        register_count=register_count,
        max_integer_bits=max_integer_bits,
        max_program_steps=max_program_steps,
    )
    free_registers = list(range(register_count))
    instructions: list[ALUInstruction] = []

    def allocate() -> int:
        if not free_registers:
            raise ResourceLimitError("expression requires more scratchpad registers")
        return free_registers.pop(0)

    def release(index: int) -> None:
        if index in free_registers:
            raise RuntimeError("internal arithmetic compiler attempted double release")
        free_registers.append(index)
        free_registers.sort()

    def compile_node(node: _Expression) -> int:
        if isinstance(node, _Number):
            destination = allocate()
            instructions.append(
                ALUInstruction(ALUOp.SET, node.value, RegisterRef(destination))
            )
            return destination
        if isinstance(node, _Unary):
            register = compile_node(node.operand)
            if node.operator == "-":
                instructions.append(
                    ALUInstruction(
                        ALUOp.SUB, 0, RegisterRef(register), RegisterRef(register)
                    )
                )
            return register
        if isinstance(node, _Binary):
            left = compile_node(node.left)
            right = compile_node(node.right)
            opcode = {
                "+": ALUOp.ADD,
                "-": ALUOp.SUB,
                "*": ALUOp.MUL,
                "/": ALUOp.DIV,
            }[node.operator]
            # Destination aliases src1 deliberately: the scratchpad resolves
            # both typed operands before committing this instruction.
            instructions.append(
                ALUInstruction(
                    opcode, RegisterRef(left), RegisterRef(left), RegisterRef(right)
                )
            )
            release(right)
            return left
        raise TypeError("unknown parsed arithmetic node")

    result_register = compile_node(parsed._root)
    trace = scratchpad.execute_program(tuple(instructions))
    exact_value = scratchpad.read(RegisterRef(result_register))
    if isinstance(exact_value, bool):
        raise RuntimeError("arithmetic compiler unexpectedly produced a boolean")
    return ArithmeticPromptResult(
        original=parsed.original,
        normalized_expression=parsed.normalized_expression,
        value=exact_value,
        instructions=tuple(instructions),
        trace=trace,
    )


__all__ = [
    "ArithmeticPromptError",
    "ArithmeticPromptResult",
    "ParsedArithmeticPrompt",
    "execute_arithmetic_prompt",
    "parse_arithmetic_prompt",
]
