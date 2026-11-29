# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Q-miu QZ1 reference primitives.

The standard-library surface exposes deterministic reference kernels and the
exact scratchpad. Optional PyTorch model, training, and runtime components live
in separate modules so a base installation remains lightweight.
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
