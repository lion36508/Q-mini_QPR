# Open issue audit — QZ1 V2

**Audit date:** 2026-12-11  
**Frozen V1 main:** `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`  
**V1 archive branch:** `archive/qz1-v1-frozen-2026-12-11`  
**V2 branch:** `model/qz1-v2-isolation`  
**Latest fully test-validated V2 code commit:** `fb11efc9528b9f6c5483b9c93e961952380ccd12` (run #81)

The detailed risk classification is in [ISSUE_TRIAGE.md](ISSUE_TRIAGE.md). The repository has 12 open issues. They are broad engineering/research
specifications, not 12 simple defects. V2 implementation status and remaining
acceptance gates are:

| Issue | V2 status | Remaining acceptance gates |
|---|---|---|
| #4 Quantization / numerical core / container | **Partially implemented.** Versioned five-symbol quantization, Base-5/CSD6, GroupLiquidLinear/STE, RMSNorm, Add/Sub reference, Muon-5Sym, SWR/Fisher reference and QMA6 writer/reader have V2 code/tests. | Optimizer-integrated EMA freeze tracking; further fuzz/property coverage; packed execution integrated into a V2 model; equal-storage/equal-quality QAT; CPU/ARM/accelerator kernels and hardware evidence. QMA6 is not a historical .qma decoder. |
| #5 ZAME-6 memory and benchmarks | **Partially implemented.** Integrated ZAME6 core/runtime includes per-head Top-K routing, Delta writes, optional dual-clock/rank-2/signed-power, Hopfield/N-gram caches, rank-16 microbrain and per-stream resets. MQAR, overwrite, Parity, Mod-3 and S5 generators exist. | Run controlled memory/collision/distractor/capacity sweeps, multi-seed results, matched baselines, state/activation accounting and measured latency/quality. |
| #6 Exact chunkwise scan / GPU-TPU | **Partially implemented.** Affine oracle and Hillis-Steele prefix reference pass every-prefix, Delta boundary, EOS, chunk and gradient tests. | Low-rank scan, work-efficient fused backend, CUDA/TPU parity and speed/memory reports. Hillis-Steele is O(T log T), not a production kernel. |
| #8 Consolidated six-layer roadmap | **Open.** Tested components exist, not a completed six-layer neural-symbolic model. | Complete V2 architecture, integration, training and acceptance evidence. |
| #11 master_fix.py audit | **Partially addressed / source-blocked.** V2 independently covers recurrence bounds, EOS and router batch independence. | Original proposal source was truncated and is absent. Source-specific audit requires the complete file and provenance/license. |
| #12 Project vision | **Open.** | No trained 5B model, frontier superiority, 4GB phone result or zero-multiplier silicon evidence. |
| #13 Exact ALU / operand binding | **Partially implemented.** Exact Python int/Fraction ALU, typed operations, rollback, resource limits and narrow fail-closed arithmetic parser are tested. | General natural-language extraction, learned operand binding/controller integration and held-out math accuracy. |
| #14 Sparse compute / MoE / MTP | **Partially implemented.** Point-wise Top-K expert FFN and auxiliary MTP heads have causality, batch-independence, padding and reset tests. | Distribution-preserving speculative decoding, expert capacity/overflow/load-collapse studies, fused sparse kernels and matched quality/speed results. |
| #15 Reproducible training / first checkpoint | **Open.** No V2 language model, tokenizer/data manifest, approved corpus, sampler/trainer, strict resume pipeline or trained checkpoint exists yet. | Build these; run Nano-scale overfit, held-out language and cognitive evaluation; publish reproducible checkpoint and metrics. |
| #16 Cognitive controller / verifier / safe memory | **Partially implemented foundations only.** Rank-16 fast memory, exact ALU and replay/Fisher references exist. | Trained typed controller, calibrated uncertainty, held-out self-review gain, privacy/poisoning/staleness tests and consolidation ablations. |
| #17 Offline 4GB phone | **Blocked on runtime/hardware evidence.** | Packed inference, ARM/NEON parity, Android runtime and named-device memory/latency/thermal/energy benchmark. |
| #19 Memory-first curriculum | **Open.** Task generators are not training evidence. | Licensed corpus, reproducible trainer, held-out tasks, multiple seeds, matched-token/compute comparisons, ablations and negative results. |

## Provenance warning

Merged PRs do not all belong to frozen V1 main. PRs #20/#21/#22/#26, #28 and
#30 were stacked on intermediate feature branches. V2 records exact source
branch/commit in `PORTING_LEDGER.md`; feature-branch work is not attributed to
frozen main.

## CI evidence

The V2-only matrix passed **197 tests per Python version** on Python 3.10,
3.11, 3.12 and 3.13 at code commit
`fb11efc9528b9f6c5483b9c93e961952380ccd12` ([run #81](https://github.com/lion36508/Q-mini_QPR/actions/runs/48793041448)). Run #79 had two failing regression tests; their fixtures/assertions were corrected and #81 passed. This validates the current research-component suite, not training quality or hardware.

Close an issue only when its acceptance criteria have reproducible CI,
held-out results and hardware reports where applicable.
