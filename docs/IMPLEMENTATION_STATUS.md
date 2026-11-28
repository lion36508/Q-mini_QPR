# Implementation status and compatibility boundary

**Release:** QZ1 reference foundation 0.2.0  
**Status:** Executable reference kernels; not a complete AI model.

## Implemented in this milestone

| Component | Implementation | Evidence required before production use |
|---|---|---|
| Five-symbol quantizer | Deterministic scalar threshold mapping and flattened Group-N scaling | Compare with baseline packer and source weights |
| Base-5 codec | Three code IDs per byte, canonical zero padding, explicit symbol count | Reconcile against a verified archive specification |
| Original delta memory | Sequential 2D gated delta-rule update and matrix read | Numeric parity against framework kernels |
| Cayley rotation | Dense real-skew Cayley transform computed by partial-pivoted solve | Randomized orthogonality, conditioning and half-turn stress tests |
| Cayley-Delta memory | Orthogonal key-space transport followed by gated delta update | Independent PyTorch/NumPy parity, gradients, long-sequence tests |
| Package | Installable Python package, Python 3.10+, zero runtime dependencies | Build/install across supported operating systems |
| Tests | Boundary, exhaustive packing, matrix identity, Cayley invariants and invalid-input tests | Property tests, fuzzing, coverage and sustained numerical stress |

## Compatibility boundary

This code defines a **new QZ1 reference behavior** from the research specification. It does not establish compatibility with the historical .qma artifact.

This milestone does not recover or infer the historical archive header, offsets, byte order, compression, checksums, symbol mapping, tensor ordering, legacy per-tensor scales, tensor shapes, tokenizer, data, checkpoint, or inference behavior.

Do not use this package to decode or rewrite an old .qma file. A legacy decoder must be added only after its format is supported by source code, a written specification, and known-good binary fixtures.

## Quantizer contract

The scalar thresholds and tie behavior match docs/ARCHITECTURE.md. Group scales use:

    max(min_scale, scale_multiplier * mean(abs(group)))

The last partial group uses its actual number of elements. The current Python reference keeps scales as Python floats; it does not specify an on-disk FP16/FP32 representation.

## Base-5 contract

For code IDs c0, c1, and c2 in [0, 4]:

    byte = c0 + 5*c1 + 25*c2

The packer pads the final incomplete triple with zero IDs. The symbol count is mandatory at decode time. Non-zero padding, byte values above 124, truncated input and length mismatches are rejected.

## Delta-memory contract

The baseline reference update is:

    S' = alpha * S * (I - beta * k * k^T) + beta * v * k^T

Matrix shape is [value_dim, key_dim]. Keys and queries must be finite and L2-normalized. Alpha is constrained to [0, 1], beta to [0, 2]. This implementation is the sequential correctness baseline.

## Cayley-Delta contract

The experimental update is:

    Q = (I - Omega / 2) * inverse(I + Omega / 2)
    S' = alpha * S * Q * (I - beta * k * k^T) + beta * v * k^T

Omega must be real and skew-symmetric; key must be unit-normalized. The reference uses a dense partial-pivoted solve and has no third-party runtime dependency. See the [Cayley-Delta contract](CAYLEY_DELTA.md) for proofs, bounds, cost, and test coverage.

This is not an optimized backend or a trainable model layer. The original Delta-Rule remains available for parity comparisons.

## Explicitly not implemented yet

There is no language-model graph, tokenizer, archive container, training loop, optimizer, checkpoint manager, data pipeline, generation API, CPU-optimized/GPU backend, model card, benchmark harness, or Hugging Face demo in this milestone.

## Validation command

From the repository root:

    python -m compileall -q src tests
    python -m pip install --no-deps .
    python -m unittest discover -s tests -v

The GitHub Actions workflow executes these checks on Python 3.10, 3.11, 3.12 and 3.13.
