# SPDX-License-Identifier: Apache-2.0
"""Q-miu QZ1 reference primitives.

This package exposes small deterministic reference kernels. It is not a
loader for the historical QMA archive and does not implement a full model; optional PyTorch blocks live in separate modules.
"""
from .cayley_delta import cayley_delta_update, cayley_rotation
from .delta_memory import delta_update, read_memory, zero_state
from .exact_number import ExactNumberRecord, encode_exact_number
from .scratchpad import (
    ALUError,
    ALUInstruction,
    ALUOp,
    ExactScratchpad,
    ExecutionResult,
    RegisterRef,
)
from .quantization import (
    CODEBOOK,
    CODEBOOK_ID,
    QuantizedTensor,
    dequantize_groupwise,
    pack_base5,
    quantize_groupwise,
    quantize_symbol,
    unpack_base5,
)

__all__ = [
    "ExactNumberRecord",
    "encode_exact_number",
    "ALUError",
    "ALUInstruction",
    "ALUOp",
    "ExactScratchpad",
    "ExecutionResult",
    "RegisterRef",
    "CODEBOOK",
    "CODEBOOK_ID",
    "QuantizedTensor",
    "cayley_delta_update",
    "cayley_rotation",
    "dequantize_groupwise",
    "delta_update",
    "pack_base5",
    "quantize_groupwise",
    "quantize_symbol",
    "read_memory",
    "unpack_base5",
    "zero_state",
]

__version__ = "0.3.0"
