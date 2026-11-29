# ZAME-6 Memory — Current Reference Contracts

**Status:** partial research primitives, not an integrated six-part production memory.

## Implemented pieces

### Sparse-bank Delta reference
- Top-k event-frozen sparse bank updates.
- Stable routing tie-break by lower bank index.
- Optional token-validity mask; padded positions freeze all banks.
- Finite hidden/state validation and batch/causality tests.
- Dense PyTorch reference only; no measured inactive-bank DRAM skip or speedup claim.

See `qz1.sparse_bank_memory.SparseBankDeltaMemory` and PR #23.

### Fixed-capacity Hopfield-style cache
- Configurable capacity with default 64 slots.
- Normalized keys, finite values, per-stream state.
- Cosine similarity retrieval with Sparsemax-normalized non-negative weights.
- Repeated-key overwrite at a configurable cosine threshold.
- Lowest-index empty-slot allocation.
- Deterministic LRU eviction; oldest access wins and lowest slot index breaks ties.
- Optional read access updates; time metadata cannot move backwards.
- Functional read/write returns new state and preserves caller-owned input state.
- State bytes are fixed by batch size, capacity, key width and value width, independent of sequence length.

See `qz1.memory.HopfieldCache` and PR #27.

## State byte accounting

For batch size B, capacity C, key width K and value width V, key/value dtype size s bytes and int64 last-access metadata, the state uses:

[
B C (K+V)s + B C + 8 B C
]

The boolean validity tensor contributes one byte per element in the current PyTorch reference. The formula excludes Python object/container overhead and model parameters.

## Not yet integrated or proven

The following remain independent acceptance gates:
- one integrated ZAME-6 controller coordinating every memory subsystem;
- dual-clock channel allocation with causal state semantics;
- structured rank-2 transport integrated into event-frozen bank updates;
- signed-power readout and its matched ablation;
- a trained retrieval/overwrite curriculum and held-out MQAR, distractor and capacity sweeps;
- cross-store conflict/duplication governance and privacy/poisoning tests;
- low-rank or fused sparse kernels with profiler-confirmed inactive-bank savings;
- long-sequence memory/RAM and target-device measurements.

A fixed-size state tensor is not evidence of unlimited context or O(1) total memory across increasing capacity. A sparse top-k router in a dense Python loop is not a measured accelerator speedup.


### Bounded exact N-gram copy cache
- Exact int64 context tuples map to the next observed token; no approximate hash lookup.
- Configurable order and capacity with deterministic LRU eviction.
- Duplicate exact contexts overwrite their continuation.
- Right-padding does not update cache entries or rolling history.
- Document reset clears both rolling history and cache by default, preventing cross-document leakage.
- Explicit context lookup returns a no-hit sentinel for absent entries; the caller decides whether to use language-model fallback.
- Fixed state includes contexts, next-token IDs, validity, LRU timestamps, rolling history and history length.

See `qz1.memory.BoundedNgramCopyCache` in PR #28.

The N-gram table is a deterministic copy baseline, not a learned cache. It has not been shown to improve general language modelling or reasoning and must be evaluated against a no-cache control before use in a training or inference policy.
