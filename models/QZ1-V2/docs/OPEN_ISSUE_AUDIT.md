# Open issue audit — QZ1 V2

**Audit date:** 2026-12-11  
**Source baseline:** V1 commit `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`  
**V2 branch:** `model/qz1-v2-isolation`  
**Frozen V1 branch:** `archive/qz1-v1-frozen-2026-12-11`

This audit lists all 12 issues currently open in the repository. Issues are
program specifications, not all immediate defects. A requirement is not
marked complete unless V2-owned code/tests or reproducible benchmark evidence
exist. V1 work is credited as reference evidence but does not automatically
close a V2 acceptance gate.

| Issue | Workstream | V1 evidence at snapshot | V2 status |
|---|---|---|---|
| #4 | Core architecture, quantization, runtime, integration and release roadmap | Five-symbol quantization/base-5 references and a partial QMA6/CSD6/GroupLiquidLinear workstream exist; historical archive compatibility, packed inference, full end-to-end integration and device evidence remain open. | **Open.** V2 starts with the affine/Delta correctness port; quantization/runtime design and end-to-end evidence remain. |
| #5 | ZAME-6 memory and recall benchmarks | Event-frozen sparse-bank and Hopfield references are present in frozen V1 main. The exact N-gram cache was added by merged PR #28 on feature branch `feat/ngram-copy-cache-after-hopfield`; it is not part of frozen V1 main. Full six-part ZAME-6 integration, dual-clock retention, rank-2 transport, signed-power readout, rank-16 microbrain and capacity/interference benchmarks remain open. | **Partially implemented.** V2 now owns independent sparse-bank, fixed-capacity Hopfield and exact N-gram cache primitives with ported tests. They are not composed into a single ZAME-6 graph; dual-clock memory, rank-2 transport, signed-power readout, rank-16 microbrain, end-to-end retrieval and capacity/interference reports remain open. |
| #6 | Exact chunkwise/parallel recurrence and accelerator path | Generic affine sequential oracle and Hillis-Steele prefix reference exist in V1. The V1 contract explicitly leaves low-rank scans, full Delta boundary/EOS parity and GPU/TPU kernels open. | **Partially implemented.** V2 now has an independently owned affine oracle and Delta adapter with gate boundaries, EOS reset, chunk continuation and gradient tests. Low-rank scan and optimized backends remain open. |
| #8 | Consolidated six-layer program roadmap | Many isolated reference modules and partial PR work exist; the master issue itself remains a roadmap. | **Open.** Track each layer through its own tests and evidence; do not treat a long feature list as an integrated model. |
| #11 | Audit of the proposed `master_fix.py` | The referenced source was absent/truncated; V1 has separate affine scan, sparse-bank and exact-ALU components. | **Blocked for source-specific integration.** The complete original file and provenance/license are required. V2 addresses independently verifiable recurrence and EOS contracts without claiming to validate the absent proposal. |
| #12 | Canonical project vision and six-layer success criteria | V1 docs explicitly distinguish implemented references, experiments, hypotheses and future targets. No validated frontier/5B/4GB claim is present. | **Open.** Remains the parent acceptance roadmap. |
| #13 | Exact ALU, operand binding and verified math answers | Exact Python integer/Fraction scratchpad and a bounded arithmetic-expression frontend exist. | **Partially implemented.** V2 now owns a separate exact Python int/Fraction ALU and narrow fail-closed arithmetic-expression parser with typed traces. General natural-language operand binding, learned controller confidence, integration into a trained language model, and held-out math-task accuracy remain open. |
| #14 | Sparse compute, MoE and multi-token prediction | Sparse-bank memory routing has deterministic/causal hardening; it is not an MoE layer. | **Open.** No V2 MoE, MTP or distribution-preserving speculative sampler yet. |
| #15 | Reproducible training and first evaluated checkpoint | Training/data/checkpoint infrastructure and padding/objective/resume tests exist. The repository snapshot does not contain an approved complete corpus, a reproducible end-to-end training report or a validated trained assistant checkpoint. | **Open.** V2 needs its own data manifest, tokenizer contract, trainer, reproducible run and held-out report. |
| #16 | Cognitive controller, bounded reasoning, verifier and safe memory | THINK/CALL_ALU/EMIT, typed ALU, bounded halting, agenda, SWR/Fisher primitives and opt-in correction-memory scaffold exist. | **Open.** Self-review benefit, calibrated uncertainty, privacy/poisoning/staleness tests and full ablations are not demonstrated. |
| #17 | Offline 4GB phone deployment | Python CPU reference exists; packed inference, real 4GB device measurements, ARM/NEON parity, energy and thermal data do not. | **Blocked on hardware and quantized runtime.** No mobile readiness claim. |
| #19 | Memory-first training curriculum | Training correctness primitives exist, but no controlled study demonstrates a memory-first gain over language-only at matched tokens/compute. | **Open.** Requires approved data, held-out tasks, multi-seed ablations and negative-result reporting. |

## Already merged V1 engineering foundations to preserve as references

- Padding-state isolation and right-padded generation correctness.
- Objective-specific loss denominators during gradient accumulation.
- Local interrupted-vs-uninterrupted checkpoint/resume equivalence.
- Deterministic sparse-bank routing and valid-token state freezing.
- Bounded exact arithmetic prompt parsing plus Python integer/Fraction execution.
- Generic affine chronological composition and prefix-scan reference.
- Fixed-capacity Hopfield cache in frozen V1 main.
- Exact N-gram cache exists on the merged PR #28 feature branch (`e58db88...`); it is not in the frozen V1 main snapshot.

GitHub shows PRs #20–#30 merged into their recorded base branches, but several were stacked on intermediate feature branches rather than merged into `main`. Do not infer that every merged PR's code is present in the frozen main snapshot. V2 ports and tests only the explicitly recorded sources below; production integration and performance still require separate evidence.

## V2 work order

1. Exact recurrent mathematics, EOS/reset semantics, full sequential/parallel forward and gradient parity.
2. Memory components one at a time, each with an ablation and bounded-state report.
3. Exact ALU and typed controller integration with prompt-to-result verification.
4. Sparse compute/MoE/MTP only after causal and distributional correctness contracts.
5. V2 tokenizer, legally approved data manifests, reproducible trainer/checkpoint and Nano-scale held-out training.
6. Quantized inference format/runtime and measured device benchmarks.
7. Only close an issue after its acceptance criteria are met and CI/reports are attached.

## Non-negotiable evidence rule

The V1 source and its tests are a reference. V2 must own its implementation,
tests, configuration, package identity and checkpoints. No V1 runtime import
is allowed. “Designed”, “ported”, “unit-tested”, “trained”, “benchmarked” and
“deployed” are distinct statuses.
