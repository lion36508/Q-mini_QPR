# V2 GroupLiquidLinear and Q5 Add/Sub reference

## Scope and provenance

This V2-owned PyTorch implementation is ported from PR #30 head
`9ca61fe75cc6b2f21768660aed7bfa15f40d1f28` on branch
`feat/group-liquid-linear-ste-and-addsub-reference`. That PR was stacked on
an intermediate quantization feature branch; the code was not part of frozen
V1 main commit `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`.

The code is a research/training reference, not a packed inference runtime,
zero-multiplier kernel or silicon implementation.

## Quantized weight groups

Each output row is right-padded to a multiple of the configured group size
(default 64). Group statistics are computed in float32:

- mean absolute weight;
- RMS weight;
- kappa = RMS / (mean-absolute + epsilon);
- adaptive multiplier c_adapt = clamp(1.4217 + 3.5*(kappa - sqrt(pi/2)), 1.25, 2.45).

An initial scale is computed from c_adapt * mean_absolute. A first Q5-v2
quantization selects codebook symbols. One least-squares scale-refinement step
is then applied:

    s_LM = sum(w * q0) / sum(q0^2)

The implementation uses the initial scale if the denominator is zero, clamps
the candidate to [2^-12, 16], and optionally encodes/decodes it through the
six-bit CSD codec. Since the CSD maximum is 14, a decoded scale can be lower
than a candidate in (14,16]; this saturation is visible in the exported
metadata. The V2-only module imports only `qz1_v2.quantization`.

## Liquid straight-through estimator

The forward interpolation is:

    w_eff = (1-alpha) * w + alpha * q

The custom backward uses the specified clipped STE mask. The dampening loss
is explicit and differentiable. The cosine hardness schedule reaches alpha=1
at the configured hold fraction. This is not a complete EMA flip/freeze
tracker integrated with an optimizer.

## Q5 Add/Sub reference

For each group, signed code partitions form:

    A_0.5 = sum(x for code=+0.5) - sum(x for code=-0.5)
    A_1.5 = sum(x for code=+1.5) - sum(x for code=-1.5)
    z = 0.5*(A_0.5 + A_1.5) + A_1.5

The CSD mantissa is applied using shift/add forms:

- 1.00*z
- z + z/4
- z + z/2
- 2*z - z/4

The dyadic exponent is applied with `ldexp`. The reference is differentiated
with respect to input activations and parity-tested against a conventional
linear operator using the same dequantized Q5 weights. PyTorch reductions
and arithmetic are not proof of a physical no-multiplier datapath.

## RMSNorm

RMSNorm computes mean-square and inverse root in float32, then casts the
normalized activation to the input dtype before applying the learned scale.

## API

- `GroupLiquidLinear`
- `liquid_alpha_schedule`
- `RMSNorm`
- `matmul_5sym_addsub`

The GroupLiquidLinear exporter remains a component-level reference dictionary. The separate `qz1_v2.qma_v2` API writes the versioned QMA6 container documented in `docs/QMA6_FORMAT.md`. It is not a historical `.qma` decoder or an integrated packed inference runtime.

## Remaining acceptance gates

- EMA flip/freeze tracking integrated with optimizer updates.
- Optimizer-integrated EMA flip/freeze tracking.
- Muon-5Sym parameter partition and update implementation.
- Independent reference parity for every supported quantizer and operator.
- Equal-storage/equal-quality downstream QAT evaluations.
- CPU/ARM and accelerator kernel profiling and hardware synthesis.
