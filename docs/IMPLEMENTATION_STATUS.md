# Implementation status and compatibility boundary

**Release:** QZ1 reference foundation 0.1.0  
**Status:** Initial executable reference kernels; not a complete language model.

## Implemented in this milestone

| Component | Implementation | Evidence required before production use |
|---|---|---|
| Five-symbol quantizer | Deterministic scalar threshold mapping and flattened Group-N scaling | Compare with baseline packer and source weights |
| Base-5 codec | Three code IDs per byte, canonical zero padding, explicit symbol count | Reconcile against a verified archive specification |
| Delta memory | Sequential 2D gated delta-rule update and matrix read | Numeric parity against an independent oracle and framework kernels |
| Package | Installable Python package, Python 3.10+, zero runtime dependencies | Build/install across supported operating systems |
| Tests | Unit tests for boundaries, exhaustive 5^3 triplets, corruption checks, memory identities and validation | Coverage, fuzzing, property tests and long-sequence numerical stress |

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

The reference update is:

    S' = alpha * S * (I - beta * k k^T) + beta * v k^T

- Matrix shape: [value_dim, key_dim].
- Key and query must be finite and L2-normalized.
- alpha is constrained to [0, 1].
- beta is constrained to [0, 2].
- Inputs are not mutated; returned matrices/vectors are immutable tuples.
- This implementation is a sequential correctness oracle, not a parallel or accelerated kernel.

## Explicitly not implemented yet

There is no language-model graph, tokenizer, archive container, training loop, optimizer, checkpoint manager, data pipeline, generation API, CPU/GPU backend, model card, benchmark harness, or Hugging Face demo in this milestone.

## Validation command

From the repository root:

    python -m compileall -q src tests
    python -m unittest discover -s tests -v
    python -m pip install --no-deps .

The GitHub Actions workflow executes these checks on Python 3.10, 3.11, 3.12 and 3.13.
