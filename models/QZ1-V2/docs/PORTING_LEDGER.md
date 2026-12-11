# V1-to-V2 technology porting ledger

Every port is independently implemented under qz1_v2; V2 has no runtime
imports from legacy qz1, qmini or qz1_training.

| V1 source path | Exact source provenance | V2 implementation | Decision | Independent tests | Evidence / limits |
|---|---|---|---|---|---|
| src/qz1/affine_scan.py | Frozen V1 main: 7b260b805b5f5c874763a0c38fc98fe0fe88fb97 | src/qz1_v2/affine_scan.py | Independent reference port | tests/test_affine_scan.py | Chronological affine prefix oracle; O(T log T), not optimized. |
| src/qz1/delta_memory.py + src/qz1/affine_scan.py | Frozen V1 main: 7b260b805b5f5c874763a0c38fc98fe0fe88fb97 | src/qz1_v2/delta_scan.py | New exact affine adapter | tests/test_delta_scan.py | Full Delta gate range, EOS-before-current-write reset, chunk continuation and gradient parity. No optimized GPU/TPU kernel claim. |
| src/qz1/scratchpad.py | Frozen V1 main: 7b260b805b5f5c874763a0c38fc98fe0fe88fb97 | src/qz1_v2/scratchpad.py | Independently namespaced exact ALU; checkpoint format changed to V2 ID | tests/test_scratchpad.py | Exact integer/Fraction arithmetic, typed booleans, bounded operations, rollback and strict V2 state schema. |
| src/qz1/math_parser.py | Frozen V1 main: 7b260b805b5f5c874763a0c38fc98fe0fe88fb97 | src/qz1_v2/math_parser.py | Ported narrow, fail-closed arithmetic grammar | tests/test_math_parser.py | Typed prompt-to-ALU trace, exact decimals/large integers, malformed/code-like input rejection and resource-limit tests. Not a general natural-language parser. |
| src/qz1/sparse_bank_memory.py | Frozen V1 main: 7b260b805b5f5c874763a0c38fc98fe0fe88fb97; PR #23 hardening also merged to main | src/qz1_v2/memory/sparse_bank.py | Independent port of isolated sparse-bank primitive | tests/test_sparse_bank_memory.py | Fixed-state top-k event-frozen memory, deterministic routing and valid-token masks. Not full ZAME-6. |
| src/qz1/memory/hopfield.py | Frozen V1 main: 7b260b805b5f5c874763a0c38fc98fe0fe88fb97; PR #27 merged to main | src/qz1_v2/memory/hopfield.py | Independent port of fixed-capacity associative cache | tests/test_zame6.py | Sparsemax reads, exact overwrite, deterministic LRU, per-stream state. Not unlimited context. |
| src/qz1/memory/ngram_copy.py | PR #28 head: e58db88ba8a9acf97a3dbb24b1e1489a0212da77, branch feat/ngram-copy-cache-after-hopfield; PR #28 base was the Hopfield feature branch, not main | src/qz1_v2/memory/ngram_copy.py | Independent port from merged feature-branch source | tests/test_zame6.py | Exact int64 N-gram copy table with bounded LRU and document reset; deterministic copy baseline, not learned retrieval. |

## Merged-PR provenance caution

GitHub reports PRs #20–#30 as merged, but not every one was merged into
main. PR #20, #23, #24, #25, #27 and #29 used main as their base.
PR #21, #22, #26, #28 and #30 were merged into intermediate feature branches.
Do not treat all of their code as present in frozen V1 main.

| Issue #5 dual-clock contract | GitHub Issue #5 design specification, 2026-12-11 | src/qz1_v2/memory/dual_clock.py | New V2 reference implementation | tests/test_dual_clock.py | Anchor/working-channel allocation, four log-spaced poles, retention vector, active-bank freeze and finite-horizon fit diagnostic. Not yet integrated into sparse-bank update. |
| Issue #5 structured plane rotation | GitHub Issue #5 design specification, 2026-12-11 | src/qz1_v2/memory/plane_rotation.py | New V2 reference implementation | tests/test_plane_rotation.py | O(d_k) per value row, deterministic degenerate fallback, inverse-angle/norm/gradient tests. No dense transform or inverse in production path. |
| Issue #5 signed-power readout | GitHub Issue #5 design specification, 2026-12-11 | src/qz1_v2/memory/signed_power.py | New V2 ablation helper | tests/test_signed_power.py | Explicit sign(x)*abs(x)^p; no implicit normalization. Not enabled by default. |

| Issue #5 integrated memory core | GitHub Issue #5 contract, 2026-12-11 | src/qz1_v2/memory/zame6.py | New V2 ZAME6 composition | tests/test_zame6_integrated.py | Per-example/head top-k stable routing, selected-bank Delta write, optional dual-clock decay/plane rotation/signed-power, caller-owned state and diagnostics. Does not integrate Hopfield/N-gram caches into the core and is not a trained language model. |

A port is not an integrated model capability until it is wired through V2
model/controller APIs and evaluated on held-out tasks.
