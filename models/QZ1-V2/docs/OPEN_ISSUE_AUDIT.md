# Open issue audit — QZ1 V2

**Audit date:** 2026-12-11  
**Frozen V1 main commit:** 7b260b805b5f5c874763a0c38fc98fe0fe88fb97  
**V2 development branch:** model/qz1-v2-isolation  
**Frozen V1 branch:** archive/qz1-v1-frozen-2026-12-11

The repository has 12 currently open issues. They are engineering/research
specifications, not 12 simple defects. A requirement is not marked complete
without V2-owned code/tests or reproducible benchmark evidence. A component
present in V1 is a reference, not automatically a V2 capability.

| Issue | Workstream | Frozen V1 main evidence | V2 status |
|---|---|---|---|
| #4 | Architecture, quantization, runtime and integration | Base five-symbol quantization and base-5 reference exist. PR #29 adds versioned quantizer/six-bit scale codec on main. GroupLiquidLinear / STE (PR #30) was merged into a feature branch, not frozen main. Historical archive compatibility, QMA container, packed inference and integrated hardware evidence remain open. | **Open.** V2 has no neural model, packed format, quantized inference kernel or measured model-quality comparison yet. |
| #5 | ZAME-6 memory and recall benchmarks | Sparse-bank Delta reference and fixed-capacity Hopfield cache are in frozen main. Exact N-gram copy cache is from PR #28 head e58db88... on a feature branch, not frozen main. Full dual-clock retention, rank-2 transport, signed-power readout, rank-16 microbrain and full benchmark suite are not in the V1 main snapshot. | **Partially implemented.** V2 owns independently namespaced sparse-bank, Hopfield and N-gram references, dual-clock retention, rank-2 plane rotation and signed-power readout, plus an integrated ZAME6 step/sequence memory core with per-head top-k routing and exact Delta writes. The rank-16 microbrain, full cache composition into the memory state, benchmark generators, retrieval/capacity reports and trained-model ablations remain open. |
| #6 | Exact chunkwise recurrence and accelerator path | PR #25 adds a generic affine sequential oracle and Hillis-Steele prefix reference to main. It is O(T log T), not a work-efficient fused kernel. | **Partially implemented.** V2 owns the affine oracle and Delta adapter with exact alpha in [0,1], beta in [0,2], EOS-before-current-write reset, chunk continuation and gradient tests. Low-rank scan, work-efficient GPU/TPU execution and performance reports remain open. |
| #8 | Consolidated six-layer roadmap | Main contains separate research primitives; the complete six-layer program remains a roadmap, not one integrated model. | **Open.** Each layer remains separately gated by contracts, tests, training and benchmarks. |
| #11 | Audit proposed master_fix.py | The proposal source was absent/truncated in the issue record. V1 main contains independent affine scan, sparse-bank router and exact ALU components, not the missing submitted file. | **Partially addressed.** V2 tests recurrence boundary/EOS semantics and ports isolated routing. Source-specific audit of master_fix.py is blocked until the complete original source and provenance/license are available. |
| #12 | Canonical project vision and six-layer success criteria | V1 main docs correctly label reference, experimental and future work. No trained 5B model, frontier superiority or 4GB phone deployment evidence is present. | **Open.** Parent acceptance roadmap. Do not collapse design ambition into implementation status. |
| #13 | Exact ALU, operand binding and verified math answers | Exact Python int/Fraction scratchpad and bounded arithmetic-expression parser exist on main (PR #24). Parser is not general natural-language operand binding. | **Partially implemented.** V2 owns an exact int/Fraction ALU and fail-closed arithmetic expression parser with typed traces, rollback and resource limits. General language operand binding, trained controller selection, model integration and held-out math accuracy remain open. |
| #14 | Sparse compute, MoE and multi-token prediction | Sparse-bank top-k routing exists; it is not a routed expert FFN, MTP head or distribution-preserving speculative decoder. | **Open.** V2 has no MoE, MTP or speculative sampler. |
| #15 | Reproducible training and first evaluated checkpoint | Training/data/checkpoint infrastructure exists in main. PRs #20/#21/#22/#26 were merged to an intermediate branch, not directly to main; do not assume their exact changes are in this frozen snapshot without code-level verification. Main snapshot does not contain an approved corpus plus a completed reproducible training/evaluation report or validated assistant checkpoint. | **Open.** V2 needs its own tokenizer/data provenance, sampler, trainer, strict resume, Nano-scale overfit, held-out report and checkpoint. |
| #16 | Cognitive controller, adaptive reasoning, verifier and safe memory | V1 has THINK/CALL_ALU/EMIT, exact scratchpad, bounded halting, agenda, SWR/Fisher and opt-in memory scaffold. Measured self-review gains, calibrated uncertainty and comprehensive privacy/poisoning/staleness evidence are not demonstrated. | **Open.** V2 has not integrated a trained controller, verifier or governed episodic memory. |
| #17 | Offline 4GB phone deployment | CPU PyTorch references exist. No integrated packed inference runtime or reproducible named-device 4GB ARM performance/thermal/energy report is in the snapshot. | **Blocked on runtime and hardware evidence.** No mobile readiness claim. |
| #19 | Memory-first training curriculum | Curriculum specification and some training-correctness work exist; no controlled matched-token/compute study demonstrates memory-first gains in held-out language/retrieval/reasoning. | **Open.** Requires legal corpus, held-out benchmarks, multi-seed ablations and negative-result reporting. |

## V2-owned work committed so far

- Affine chronological scan oracle and exact Delta-memory adapter.
- EOS/document reset contract: reset old state before current-token write, retaining that token's write in the new document.
- Exact integer/Fraction scratchpad ALU with typed opcodes, atomic rollback, bounded integer growth and V2-specific state format.
- Narrow arithmetic expression parser that rejects unsupported prose/code-like inputs instead of using eval.
- Sparse-bank recurrent memory, fixed-capacity Hopfield associative cache and exact N-gram copy cache.
- Dual-clock channel retention, rank-2 plane rotation and signed-power readout as independent ablations.
- Integrated ZAME6 forward_step/forward_sequence memory engine with selected-bank-only updates, per-stream counters and optional memory diagnostics.
- V2 namespace isolation, porting ledger and independent component tests.

## Merged PRs: what “merged” actually means

The PRs are merged into their recorded base branch, not necessarily main.
PR #20, #23, #24, #25, #27 and #29 used main as their base. PR #21,
#22, #26, #28 and #30 were stacked on intermediate branches. V2's porting
ledger records each source commit/branch; do not attribute feature-branch
work to the frozen main snapshot.

## V2 work order

1. Finish exact recurrence/memory tests and integrated memory-state contracts.
2. Implement remaining ZAME-6 components separately: dual-clock retention,
   structured rank-2 transport, signed-power readout and rank-16 microbrain.
3. Build reproducible MQAR, overwrite, distractor, copy, parity, Mod-3 and S5
   benchmarks; report state bytes separately from activations.
4. Integrate typed ALU actions with a trained controller only after operand
   extraction/selection and end-to-end verification tests exist.
5. Add sparse expert routing/MTP only with causality, overflow and distribution
   preservation tests.
6. Define V2 architecture, parameter ledger, tokenizer/data provenance,
   trainer, strict resume, Nano-scale training and held-out evaluation.
7. Build packed inference and target-device runtime; measure RAM, latency,
   thermals, energy and offline behavior on a named device.
8. Close an issue only when its acceptance gates are met and CI/reports are
   attached.

## Evidence rule

The V1 source is a research reference. V2 owns its implementations, configs,
state schemas, tests and checkpoints. No V1 runtime import is allowed.
“Designed”, “ported”, “unit-tested”, “integrated”, “trained”, “benchmarked”
and “deployed” are separate statuses.
