"""Independent QZ1 V2 model package.

This package is intentionally separate from the legacy qz1/qmini packages.
It contains V2-owned reference implementations for affine Delta recurrence and exact typed arithmetic.
"""

__version__ = "0.2.0.dev0"
MODEL_FAMILY = "QZ1-V2"
IMPLEMENTATION_STATUS = "experimental-correctness-foundation"

from .scratchpad import (
    ALUError, ALUInstruction, ALUOp, ExactScratchpad, ExecutionResult,
    RegisterRef, ResourceLimitError, DivisionByZeroError,
)
from .math_parser import (
    ArithmeticPromptError, ArithmeticPromptResult, ParsedArithmeticPrompt,
    execute_arithmetic_prompt, parse_arithmetic_prompt,
)

__all__ = [
    "__version__", "MODEL_FAMILY", "IMPLEMENTATION_STATUS",
    "ALUError", "ALUInstruction", "ALUOp", "ExactScratchpad",
    "ExecutionResult", "RegisterRef", "ResourceLimitError",
    "DivisionByZeroError", "ArithmeticPromptError", "ArithmeticPromptResult",
    "ParsedArithmeticPrompt", "execute_arithmetic_prompt",
    "parse_arithmetic_prompt",
]
