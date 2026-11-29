# QZ1 versioned five-symbol boundaries and CSD scale codec

## Scope

This document describes a new reference sub-format. It deliberately does not
change the original qz1 five-symbol v1 tie convention or claim compatibility
with historical .qma archives.

## Symbol quantizer version 2

Codebook (same numeric reconstruction levels as v1):

| Code | Value |
|---:|---:|
| 0 | -1.5 |
| 1 | -0.5 |
| 2 | 0 |
| 3 | +0.5 |
| 4 | +1.5 |

Version 2 assigns threshold ties as follows:

- code 0 when u <= -1.0
- code 1 when -1.0 < u <= -0.25
- code 2 when -0.25 < u <= +0.25
- code 3 when +0.25 < u <= +1.0
- code 4 when u > +1.0

The quantize_symbol_v2 function and CODEBOOK_ID_V2 identifier mark this
behavior. Existing quantize_symbol remains v1, where exactly -1.0 belongs to
code 1. Archive metadata must identify the quantizer version; never infer it
from weights.

## Six-bit CSD dyadic scale

A 6-bit scale code consists of a 4-bit biased exponent and a 2-bit mantissa:

    scale_code = ((exponent + 12) << 2) | mantissa_code

Exponent range: -12..+3.

| Mantissa code | Value |
|---:|---:|
| 0 | 1.00 |
| 1 | 1.25 = 1 + 2^-2 |
| 2 | 1.50 = 1 + 2^-1 |
| 3 | 1.75 = 2 - 2^-2 |

Encoding first clamps the requested scale to [2^-12, 16]. It then applies the
specified exponent and ratio thresholds. The special ratio >=1.8708 case
increments the exponent (when possible) and uses mantissa code 0. Other bins
use thresholds 1.1180, 1.3693 and 1.6202.

**Representability:** the six-bit code cannot represent 16. Its largest value
is 1.75 * 2^3 = 14. The current reference therefore explicitly saturates
requested scales above 14 (including 16) to the maximum representable code.
Consumers must inspect decoded scales; do not assume a requested scale of 16
round-trips to 16.

## Bitstream layout

Four 6-bit codes are packed into three bytes, most-significant bits first:

    b0 = (s0 << 2) | (s1 >> 4)
    b1 = ((s1 & 0x0f) << 4) | (s2 >> 2)
    b2 = ((s2 & 0x03) << 6) | s3

A final partial quartet is padded with zero codes. The exact number of scales
must be stored separately. The decoder validates byte length and requires
all unused padded codes to be zero.

## Reference APIs

- quantize_symbol_v2(value)
- encode_csd_scale(scale) / decode_csd_scale(code)
- pack_scale6bit(codes) / unpack_scale6bit(payload, scale_count)

These are pure-Python format references. They do not implement QMA v2
containers, trainable QAT, GroupLiquidLinear, a hardware multiplier-free
kernel, Muon-5Sym or measured compression/performance claims.
