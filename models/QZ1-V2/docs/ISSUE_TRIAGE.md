# Q-Mini-QPR issue triage — evidence-first risk register

**Audit date:** 2026-12-11  
**Scope:** all open GitHub issues in `lion36508/Q-mini_QPR`, current V1 main, frozen V1 snapshot, V2 development branch, recent PR state and CI evidence.

## 1. Repository snapshot

Latest code-validation evidence: [V2 run #81](https://github.com/lion36508/Q-mini_QPR/actions/runs/48793041448), 197 passed on Python 3.10, 3.11, 3.12 and 3.13.

| Item | Verified state |
|---|---|
| Open issues | 12: #4, #5, #6, #8, #11, #12, #13, #14, #15, #16, #17, #19 |
| Open pull requests | 0 at audit time |
| Issue labels / assignees | No severity labels or assignees on the 12 open issues |
| Issue freshness | All 12 were created and last updated on 2026-11-29; this is a set of long-lived specifications, not 12 new daily bug reports |
| V1 frozen source | `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`, preserved on `archive/qz1-v1-frozen-2026-12-11` |
| Current main | `bd89ae3d9e3ef87dc6dda347b70f436f77188ff1` |
| PR #48 | Merged to `main` on 2026-12-11 13:09:30 UTC; this merge introduced the V2 scaffold |
| V2 development branch | `model/qz1-v2-isolation` |
| Latest fully completed V2 code-validation matrix | Commit `fb11efc9528b9f6c5483b9c93e961952380ccd12`, run #81: **197 passed** on each of Python 3.10, 3.11, 3.12 and 3.13 |
| Latest triage document update | See the branch commit containing this report; code-test evidence is run #81 on `fb11efc9528b9f6c5483b9c93e961952380ccd12` |

**Important branch distinction:** the V2 branch has commits after the PR #48 merge. Those later V2 changes are not automatically part of `main`. Do not describe V2 branch features as main-branch or production capabilities.

PRs #20–#30 are closed/merged, but they did not all target `main`. Several were stacked on intermediate feature branches. The exact base/head provenance matters; a merged feature PR is not proof that its code is in the frozen V1 main snapshot.

## 2. Severity definitions

- **P0 — integration stop:** a wrong substitution can change the model's mathematical recurrence, corrupt state, or make a release invalid. This does not necessarily mean the current main branch is actively crashing.
- **P1 — correctness / training / data-safety blocker:** must be resolved or explicitly bounded before serious training, persistent user memory, or release.
- **P2 — research / deployment gate:** large and complex work, but not a current runtime defect in the pre-alpha executable.
- **Umbrella / duplicate:** a roadmap/specification to organize, not a software defect by itself.

Severity is based on demonstrated code contracts and failure modes, not the size or dramatic wording of an issue.

## 3. Highest-risk findings

### P0 — #11 and #6: do not substitute a different recurrence

**Issues:** [#11 master_fix.py audit](https://github.com/lion36508/Q-mini_QPR/issues/11), [#6 chunkwise scan](https://github.com/lion36508/Q-mini_QPR/issues/6).

The current V1 PyTorch memory in `src/qz1/torch_memory.py` is a content-conditioned block-Cayley recurrence:

- query/key are normalized;
- each adjacent pair of key channels obtains a content-conditioned 2×2 Cayley rotation;
- the transported state is updated with per-head learned alpha and beta gates;
- reset is applied before processing the current token; valid/padding masks freeze state updates.

The generic affine scan and a simple Delta scan adapter are valuable correctness references. They are **not automatically a drop-in parallelization of the full current block-Cayley recurrence**. The proposed `master_fix.py` excerpt described in Issue #11 uses a different channel-wise alpha/state contract and omits the current content-conditioned pairwise transport. Those equations and parameter shapes must not silently replace one another.

The original `master_fix.py` is absent from both the current main tree and V2 branch tree; the issue says the submitted excerpt was truncated. Therefore:

1. do not import, merge or recreate the missing proposal from memory;
2. request the complete source and license/provenance;
3. either derive chunk composition for the actual block-Cayley recurrence, or explicitly version the different recurrence as a separate model variant;
4. require FP64 oracle, every-prefix, forward/backward, nonzero-initial-state, gate-boundary, EOS-at-every-position and chunk-boundary parity before integration.

**Current impact:** no evidence that main currently uses the missing `master_fix.py`. This is a P0 integration guard, not a claim that the absent file has been proven buggy.

### P1 — #15: training readiness is still not established

**Issue:** [#15 first reproducible checkpoint](https://github.com/lion36508/Q-mini_QPR/issues/15).

Verified improvements in current main include right-padding state isolation and objective-specific supervised denominators in `src/qz1/training.py`; the test suite includes a separate-support-denominator regression. These are real correctness improvements, so the old issue text describing PR #20/#21 as draft/unmerged is stale.

Remaining blockers:

- no approved project training corpus with license/provenance, deduplication, split hashes and contamination checks;
- no demonstrated production tokenizer trained against that corpus;
- the trainer's checkpoint accepts a caller-supplied JSON `data_cursor`; sampler/iterator reconstruction remains the data pipeline's responsibility;
- main tests cover checkpoint save/load, metadata fingerprint rejection and cursor round-trip, but do not demonstrate a complete distributed sampler/worker restart or a full corpus training replay;
- no V2 language model, trainer, trained checkpoint or held-out assistant-quality report.

`torch.load(..., weights_only=False)` is used by the trusted-local checkpoint restore path. This is pickle-based deserialization: only load checkpoints from a trusted training run. Never treat arbitrary downloaded `.pt` files as safe data.

**Impact:** starting a serious pretraining run before legal data, sampler restoration and end-to-end evaluation exist risks an irreproducible or misleading result. This is a training-readiness blocker, not proof that the current trainer corrupts every run.

### P1 — #5: finite memory is not unlimited recall

**Issue:** [#5 ZAME-6 and benchmarks](https://github.com/lion36508/Q-mini_QPR/issues/5).

V2 now has a reference ZAME6 core/runtime, per-head top-k routing, selected-bank Delta writes, optional dual-clock retention/plane rotation/signed-power, bounded Hopfield/N-gram caches, explicit rank-16 fast-weight observe/reset and deterministic MQAR/overwrite/Parity/Mod-3/S5 generators.

Still not demonstrated:

- held-out model scores on MQAR, overwrite, distractor and algorithmic tasks;
- capacity/collision/eviction/interference curves over controlled memory sizes;
- multiple seeds and matched baselines;
- real latency and state/activation memory accounting;
- that a learned language model benefits from these modules.

Every cache is finite and has eviction or collision behavior. Fixed-size state means fixed size for a configured batch/head/bank/dimension/capacity; it does not mean unlimited storage of arbitrary facts. The rank-16 microbrain's read/proposal and explicit local update are research components, not proof of general self-learning.

A recent V2 MTP review also found an aggregation edge case: zero-support horizons were diluting active-horizon loss. The V2 branch now averages only horizons with valid targets and has regression tests; this newest fix was awaiting run #79 at the audit snapshot.

### P1 — #16: user-memory governance is a release gate

**Issue:** [#16 cognitive controller and safe memory](https://github.com/lion36508/Q-mini_QPR/issues/16).

Before any persistent user/conversation memory is enabled, require explicit state ownership, inspection, deletion, per-user isolation, retention limits, provenance, poisoning resistance, stale-memory invalidation and tests that user data is not silently turned into training data. Current bounded research caches and reset APIs do not by themselves constitute a complete privacy/governance system.

### P1 — #4: quantization and archive claims must remain separated

**Issue:** [#4 silicon and quantization](https://github.com/lion36508/Q-mini_QPR/issues/4).

V2 has Q5/CSD6 reference quantization, Base-5 packing, GroupLiquidLinear/STE, RMSNorm, Add/Sub reference, Muon-5Sym and a strict QMA6 writer/reader. Still:

- QMA6 is a new format, not a historical `.qma` decoder;
- the six-bit scale grid tops out at 14 although the unconstrained scale clamp reaches 16; saturation must remain visible;
- reference PyTorch code is not a packed inference kernel or proof of multiplier-free hardware;
- downstream quality, equal-storage QAT, real storage overhead and hardware synthesis are not proven.

Never load an old archive using the QMA6 reader or claim legacy compatibility without a known-good fixture and exact decoder contract.

### P1 — #13 and #14: exact tools and sparse compute are not complete cognitive integration

**Issues:** [#13 exact ALU](https://github.com/lion36508/Q-mini_QPR/issues/13), [#14 sparse compute / MTP](https://github.com/lion36508/Q-mini_QPR/issues/14).

The ALU uses Python integers/Fraction and a deliberately narrow fail-closed arithmetic grammar. It does not solve general natural-language operand extraction, learned tool selection, confidence calibration or held-out math-answer accuracy.

The V2 Top-K expert FFN and auxiliary MTP heads are reference/training components. They do not yet establish expert-capacity/overflow/load-balancing behavior, fused sparse-kernel speedup or distribution-preserving speculative decoding. The MTP auxiliary objective must not be described as a speculative decoder.

### P1 robustness observation — non-finite memory inputs

In `src/qz1/torch_memory.py`, `BlockCayleyDeltaMemory` defaults `debug_checks=False`. Its `_safe_unit` method deliberately lets NaN/Inf propagate unless debug checks are enabled. A non-finite activation can therefore contaminate recurrent state rather than fail at the memory boundary.

This is an explicit robustness gap/assumption, not evidence that ordinary finite inputs fail. Add an always-on or production-boundary finite-value policy and a regression test before describing the runtime as fail-closed.

## 4. Remaining issues that are large but not current defects

| Issue | Classification | What it actually means |
|---|---|---|
| #17 [4GB offline phone](https://github.com/lion36508/Q-mini_QPR/issues/17) | P2 deployment gate | No packed inference runtime, named 4GB ARM device benchmark, offline run, peak-RSS, sustained thermal or energy/token report. Attempting 5B/phone deployment now is premature. |
| #19 [memory-first curriculum](https://github.com/lion36508/Q-mini_QPR/issues/19) | P2 research gate | Task generators and objective proposals are not evidence of improved language/memory quality. Requires licensed corpus, multiple seeds, ablations and matched-token/compute results. |
| #8 [consolidated roadmap](https://github.com/lion36508/Q-mini_QPR/issues/8) | Umbrella / duplicate | Its comment directs contributors to #12 as the canonical project vision. Keep it as historical roadmap context or later mark duplicate after maintainers reconcile links. |
| #12 [canonical project vision](https://github.com/lion36508/Q-mini_QPR/issues/12) | Umbrella / north star | Long-term research ambition and acceptance index; not a single actionable bug. No 5B, frontier-superiority, 4GB-phone or zero-multiplier-hardware claim is demonstrated. |

Issue #4 is also an umbrella for the quantization workstream, but it has its own distinct Layer-1 acceptance contract. Do not close it merely because other roadmap issues overlap.

## 5. Confirmed fixes versus stale issue text

- PR #20 is closed/merged; main includes padding/state isolation work.
- Main `src/qz1/training.py` has per-objective denominators; the issue's older status paragraph should not be read as current code state.
- Main includes an atomic checkpoint path, model/optimizer/scheduler/scaler and RNG state, strict metadata fingerprints and caller-supplied cursor round-trip. Full data-pipeline/distributed sampler replay remains open.
- V2 caught and fixed a real selected-bank gather-index rank bug in ZAME6. It also corrected a test that expected the wrong exception type. These fixes passed later V2 CI.
- The V2 dynamic-overwrite generator now guarantees each hot-key write changes the prior value; its test reconstructs latest writes from the token stream.
- The V2 MTP sparse-horizon aggregation correction and dynamic-overwrite oracle changes were finalized in the code history through `fb11efc9528b9f6c5483b9c93e961952380ccd12`. Run #79 exposed two test failures: one MTP test fixture omitted `requires_grad=True`, and one overwrite assertion incorrectly required all historical values to be globally unique rather than merely requiring each adjacent overwrite to change. The fixture and assertion were corrected without weakening the generator contract. Run #81 then passed all four Python versions with 197 tests each.

## 6. Correct dependency order

1. **Protect the recurrence contract:** resolve #6/#11 first. Never substitute a generic affine scan for the live block-Cayley recurrence without parity proof or a new versioned model contract.
2. **Make training reproducible:** finish #15 data provenance, tokenizer, sampler cursor restoration, interrupted/uninterrupted end-to-end resume, Nano overfit and held-out language baseline.
3. **Measure memory:** finish #5 with controlled length/capacity/collision/overwrite/distractor sweeps and matched baselines; report memory bytes separately from activations.
4. **Integrate tools safely:** connect #13 ALU to a trained controller only after operand-binding and emitted-answer verification; complete #14 expert overflow/load metrics and MTP/speculative-distribution proofs.
5. **Govern cognition:** complete #16 privacy, retention, delete, poisoning and stale-memory tests before persistent user memory.
6. **Integrate quantization:** finish #4 QMA6 bit accounting, QAT quality and packed-model path; preserve explicit incompatibility with historical .qma until fixtures exist.
7. **Deploy only after measurement:** #6 fused backend and #17 ARM/4GB deployment need measured performance, RAM, thermals and energy.
8. **Validate curriculum last:** #19 depends on a reproducible trainer, corpus, held-out benchmarks and ablation budget.

## 7. What should not happen

- Do not close issues solely because a reference module or unit tests exist.
- Do not merge a large `master_fix.py` without its full source and exact mathematical comparison.
- Do not claim unlimited memory, trained assistant quality, exact natural-language reasoning, 2.85-bit deployed storage, zero-multiplier silicon or 4GB-phone readiness from reference code.
- Do not load untrusted PyTorch pickle checkpoints.
- Do not equate a merged PR with code being present in frozen V1 main.
- Do not treat cancelled CI runs as test failures; use the final run's conclusion and per-job logs.

**Triage conclusion:** the most dangerous failure mode is an incompatible recurrence replacement (#6/#11). The largest blocker to a real trained assistant is reproducible data/training (#15). The largest unproven architecture claim is measured ZAME-6 recall/benefit (#5). Phone deployment (#17) and memory-first training (#19) are later research gates, not today's crash bugs.
