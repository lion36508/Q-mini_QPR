# GroupLiquidLinear and Q5 Add/Sub reference

## Scope

This is an optional PyTorch training/reference implementation of the Issue #4
five-symbol linear operator. It is not a packed inference runtime or a silicon
implementation.

## Quantized weight groups

Each output row is right-padded to a multiple of the configured group size
(default 64). Group statistics are computed in float32:

- mean absolute weight,
- RMS weight,
- kappa = RMS / (mean-absolute + epsilon),
- adaptive multiplier c_adapt = clamp(1.4217 + 3.5*(kappa - sqrt(pi/2)), 1.25, 2.45).

An initial scale is computed from c_adapt * mean_absolute. A first Q5-v2
quantization selects codebook symbols. One least-squares scale-refinement
step is then applied:

    s_LM = sum(w * q0) / sum(q0^2)

The implementation uses the initial scale if the denominator is zero, clamps
the candidate to [2^-12, 16], and optionally encodes/decodes it through the
six-bit CSD codec. Since the CSD maximum is 14, the decoded scale can be lower
than a candidate in (14,16]; this saturation is visible in exported metadata.

## Liquid straight-through estimator

The forward interpolation is:

    w_eff = (1-alpha) * w + alpha * q

The custom backward for the master weight is:

    grad_w = grad_output * ((1-alpha) + alpha * I(abs(w/s_final) <= 1.5))

The scalar alpha is checked to be finite and in [0,1]. The helper cosine
schedule starts at alpha_init and reaches 1 at hold_frac * total_steps.

The reference layer also provides the issue's oscillation dampening objective
over the clipped master weight and detached quantized reconstruction.

## Two-accumulator Add/Sub reference

For each group, signed code partitions form:

    A_0.5 = sum(x for code=+0.5) - sum(x for code=-0.5)
    A_1.5 = sum(x for code=+1.5) - sum(x for code=-1.5)
    z = 0.5*(A_0.5 + A_1.5) + A_1.5

The CSD mantissa is applied using shift/add forms:

- 1.00*z
- z + z/4
- z + z/2
- 2*z - z/4

The dyadic exponent is applied with ldexp. The reference is differentiated
with respect to input activations and is parity-tested against a conventional
linear operator using the same dequantized Q5 weights. The implementation uses
PyTorch reductions and is not a physical no-multiplier kernel.

## RMSNorm

RMSNorm computes mean-square and inverse root in float32, then casts the
normalized activation to the input dtype before applying the learned scale.

## API

- GroupLiquidLinear
- liquid_alpha_schedule
- RMSNorm
- matmul_5sym_addsub

The component exporter returns a reference dictionary with row/group ordering,
Base-5 symbol bytes and optional CSD scale bytes. It is not a QMA v2 archive:
there is no tensor table, CRC, endianness/container version, manifest or
historical .qma compatibility claim.

## Remaining acceptance gates

- EMA flip/freeze tracking integrated with optimizer updates.
- QMA v2 container and malformed-file/CRC tests.
- Muon-5Sym parameter partition and update implementation.
- Independent reference parity for every supported quantizer and operator.
- Equal-storage / equal-quality downstream QAT evaluations.
- CPU/ARM and accelerator kernel profiling and hardware synthesis.
