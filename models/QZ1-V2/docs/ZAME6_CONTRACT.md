# QZ1 V2 memory primitives — contract and boundaries

## Current V2-owned components

The package `qz1_v2.memory` currently contains three independent references:

1. `SparseBankDeltaMemory`: learned top-k selection over fixed recurrent Delta banks. Inactive banks are event-frozen for that token; they are not decayed.
2. `HopfieldCache`: fixed-capacity associative key/value retrieval with Sparsemax readout, overwrite threshold and deterministic LRU replacement.
3. `BoundedNgramCopyCache`: exact int64 context-to-next-token table with bounded per-stream LRU and explicit document reset.

These components have V2-owned tests copied/adapted to the `qz1_v2` namespace. Their inputs/state are caller-owned. None reads from or writes to the frozen V1 packages.

## Required isolation and lifecycle

- Use a separate state object per stream/conversation.
- Reset all relevant state at document or episode boundaries; N-gram cache defaults to clearing entries when reset is requested.
- Apply right-padding masks so invalid positions do not advance recurrent state, rolling history or cache age.
- State size is fixed for fixed batch/configuration/capacity, not independent of model dimensions or cache capacity.
- Keep caches bounded. No primitive claims unlimited context or perfect recall.

## What is not yet full ZAME-6

The issue's remaining proposed components still require V2-owned implementations and evidence:

- dual-clock retention with pinned/anchor channels and working-memory poles;
- structured rank-2 plane rotation wired into the sparse-bank recurrence;
- signed-power readout as an independent ablation;
- rank-16 nonlinear fast-weight microbrain with exact online/chunk modes;
- integrated ZAME6 module with independently switchable components;
- MQAR, overwrite, distractor, parity, Mod-3, S5, copy and multi-hop benchmarks;
- memory bytes, latency and quality reports on matched baselines.

A list of modules is not a single integrated cognitive memory. Sparse selection in a Python reference does not prove the kernel skips DRAM reads or runs faster. Exact N-gram copying is a deterministic lookup baseline, not learned generalization.

## Reference provenance

- Sparse-bank and Hopfield sources: frozen V1 main commit
  `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`.
- N-gram cache source: merged PR #28 head
  `e58db88ba8a9acf97a3dbb24b1e1489a0212da77`, branch
  `feat/ngram-copy-cache-after-hopfield`. This source was not in the frozen V1 main snapshot; it is explicitly recorded as a separate research reference.

## Acceptance gates before promoting these components

1. Run all V2 component tests and the full V2 test suite on supported Python versions.
2. Add property tests for state-shape/dtype/finiteness, batch isolation, padding invariance, resets and malformed state.
3. Add integrated sequence tests that compare cache-enabled and cache-disabled outputs without assuming the cache improves quality.
4. Benchmark MQAR/dynamic overwrite/distractor loads and length generalization with fixed seeds.
5. Report memory-state bytes separately from activations and output history.
6. Keep learned memory retrieval and deterministic N-gram copying as separate measured baselines.
