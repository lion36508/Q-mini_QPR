# Changelog

All notable project changes are recorded here. Version numbers refer to the
reference software package, not to the historical Q-Mini model or .qma archive.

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
