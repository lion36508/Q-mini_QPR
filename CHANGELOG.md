# Changelog

All notable project changes are recorded here. Version numbers refer to the
reference software package, not to the historical Q-Mini model or .qma archive.

## [0.3.0] - 2026-11-29

### Added
- Optional PyTorch differentiable multi-head Block-Cayley Delta memory.
- Content-conditioned pairwise 2x2 Cayley rotations with O(H*d_k) rotation/gate parameters.
- Strictly contractive decay cap and bounded delta write gates.
- Attention-free QMiniLDLBlock with pre-norm memory path and position-wise SwiGLU.
- Tests for baseline parity, orthogonality, exact overwrite, gradients, gradcheck,
  long-sequence state bounds, mixed precision, non-finite propagation, and causality.
- Separate CPU PyTorch CI job; core package remains free of mandatory Torch dependency.

### Explicit limits
- This is a trainable block, not a complete model or end-to-end trainer.
- No tokenizer, optimizer/checkpoint orchestration, optimized CPU/GPU kernel,
  archive loader, or quality benchmark is included.

## [0.2.0] - 2026-11-28

### Added
- Dense Cayley rotation reference computed through a partial-pivoted solve.
- Cayley-Delta memory update with skew-generator, gate, shape, and key validation.
- Automated tests for orthogonality, determinant, exact overwrite, reflection
  norm preservation, homogeneous contraction, baseline parity, and invalid inputs.
- Mathematical contract documenting proofs, state bounds, cost, and limitations.

### Changed
- Exported Cayley-Delta reference APIs from the public package.
- Updated package version and CI smoke test to 0.2.0.

### Not included
- Differentiable training layer, tokenizer, language-model graph, optimizer,
  checkpoints, optimized low-rank/Givens kernels, accelerator runtime,
  performance benchmarks, and historical .qma compatibility.

## [0.1.0] - 2026-11-28

### Added
- Deterministic five-symbol scalar and Group-N quantization reference.
- Base-5 three-symbol-per-byte packer and strict unpacker.
- Sequential 2D gated delta-memory update and read reference.
- Unit tests for quantization boundaries, all 125 symbol triplets, padding,
  malformed payloads, matrix identities, and validation failures.
- Python package metadata, CI matrix, and weekly dependency update configuration.
- Explicit implementation and legacy-format compatibility boundary.

### Not implemented
- Historical .qma decoding, tokenizer, language-model graph, training,
  checkpoints, generation runtime, optimized kernels, and benchmark results.
