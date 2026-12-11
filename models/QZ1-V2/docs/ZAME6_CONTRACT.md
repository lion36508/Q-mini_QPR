# QZ1 V2 memory primitives — contract and boundaries

## Current V2-owned components

The package qz1_v2.memory currently contains these separate references:

1. SparseBankDeltaMemory: learned top-k routing over fixed recurrent Delta
   banks. Inactive banks are event-frozen for that token.
2. HopfieldCache: fixed-capacity associative key/value retrieval with
   Sparsemax reads, overwrite threshold and deterministic LRU replacement.
3. BoundedNgramCopyCache: exact int64 context-to-next-token table with bounded
   per-stream LRU and explicit document-reset behavior.
4. DualClockRetention: deterministic near-pinned anchor channels and
   log-spaced working-memory decay poles, with a finite-horizon empirical
   retention-profile and log-log fit diagnostic.
5. apply_rank2_plane_rotation / orthonormalize_plane: structured 2D rotation
   inside the span of two key-space vectors, without a dense key_dim matrix.
6. signed_power_readout: optional sign(x)*abs(x)**power sharpening ablation.

All modules have V2-owned tests and no runtime imports from V1 packages.
These modules are independent primitives; the presence of each one does not
mean it is already wired into a single trained V2 model.

## Explicit numeric contracts

### Dual clock

For value width d_v, a deterministic half-up rounding rule selects the anchor
count: floor(d_v * anchor_fraction + 0.5). Remaining value channels are
assigned round-robin across P log-spaced positive time constants. A valid
configuration requires at least one anchor and at least P working channels.

Anchor retention is in [0.9999, 1.0]. Working retention for pole p is
exp(-1/tau_p). The finite mixture approximates multi-timescale retention
only over a declared finite horizon; it is not an exact power law.

DualClockRetention.apply expects state shape [B,M,H,d_v,d_k]. An optional
active mask of shape [B,M] or [B,M,H] freezes inactive banks exactly. The
module returns a new state and does not mutate the input.

### Plane rotation

For orthonormal u and v and state row x, define a=x·u and b=x·v. The
coordinates rotate as:

a' = cos(theta)*a - sin(theta)*b
b' = sin(theta)*a + cos(theta)*b

The implementation adds only the two plane-projection deltas to x. It does
not allocate a dense d_k x d_k transform or compute an inverse. Degenerate
or collinear vectors use a deterministic coordinate-basis fallback. The
rotation preserves Frobenius norm before subsequent decay/write operations.

### Signed-power readout

signed_power_readout(x,p) computes sign(x)*abs(x)^p exactly as specified.
It performs no hidden normalization or clipping, preserves exact zeros, and
requires p >= 1 so the derivative at zero remains finite. It is an ablation,
not a default assumption that retrieval improves.

## What is not yet full ZAME-6

The new integrated ZAME6 core composes top-k bank routing, Delta updates,
optional dual-clock decay, optional rank-2 plane rotation and optional
signed-power readout. It returns fixed-size recurrent state separately from
sequence outputs. Per-example/per-head routing avoids cross-batch coupling.

The remaining requirements include:

- integration of Hopfield and N-gram caches into a governed cache-state lifecycle (they currently remain standalone caller-owned components);
- integrating dual-clock decay and rank-2 transport into the selected-bank
  Delta update while preserving exact overwrite and event-freeze semantics;
- rank-16 nonlinear fast-weight microbrain with explicit read/update/reset;
- integrated memory diagnostics, capacity/collision/occupancy reporting;
- MQAR, dynamic overwrite, distractor, copy, parity, Mod-3 and S5 generators;
- end-to-end benchmarks and fair cache-enabled/cache-disabled ablations.

A list of independent primitives is not a full integrated memory architecture.
Sparse selection in a dense Python reference does not prove a backend skips
DRAM reads or runs faster. Exact N-gram copying is a deterministic lookup
baseline, not learned generalization.

## Reference provenance

- Sparse-bank and Hopfield sources: frozen V1 main commit
  7b260b805b5f5c874763a0c38fc98fe0fe88fb97.
- N-gram cache source: merged PR #28 head
  e58db88ba8a9acf97a3dbb24b1e1489a0212da77 on branch
  feat/ngram-copy-cache-after-hopfield. It was not in frozen V1 main.
- Dual-clock, plane rotation and signed-power are new V2-owned implementations
  of the open Issue #5 contract.

## Acceptance gates before promoting these components

1. Run all V2 component tests and the full V2 test suite on supported Python.
2. Add integrated sequence tests that compare cache/rotation/dual-clock
   branches against disabled baselines.
3. Verify beta=1 unit-key exact overwrite in the integrated model.
4. Benchmark MQAR, dynamic overwrite, distractor and algorithmic state tasks.
5. Report memory-state bytes separately from training activations.
6. Keep deterministic N-gram copy and learned retrieval as distinct baselines.
