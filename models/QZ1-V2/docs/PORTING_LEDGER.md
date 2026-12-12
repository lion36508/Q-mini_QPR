# V1-to-V2 technology porting ledger

V2 runtime code lives under `qz1_v2`; it imports no legacy `qz1`,
`qmini` or `qz1_training` packages.

| Technology | Exact provenance | V2 implementation | Tests | Limits |
|---|---|---|---|---|
| Affine scan + Delta adapter | Frozen V1 main `7b260b805b5f5c874763a0c38fc98fe0fe88fb97` | `affine_scan.py`, `delta_scan.py` | `test_affine_scan.py`, `test_delta_scan.py` | Sequential/Hillis-Steele correctness references; not optimized. |
| Exact ALU + arithmetic parser | Frozen V1 main same SHA | `scratchpad.py`, `math_parser.py` | `test_scratchpad.py`, `test_math_parser.py` | Exact int/Fraction; parser is narrow, not general natural-language understanding. |
| Sparse-bank + Hopfield | Frozen V1 main same SHA | `memory/sparse_bank.py`, `memory/hopfield.py` | `test_sparse_bank_memory.py`, `test_zame6.py` | Independent bounded primitives. |
| N-gram copy cache | PR #28 head `e58db88ba8a9acf97a3dbb24b1e1489a0212da77`, branch `feat/ngram-copy-cache-after-hopfield` | `memory/ngram_copy.py` | `test_zame6.py` | Feature-branch source, not frozen V1 main; deterministic copy baseline. |
| Dual-clock / rank-2 / signed-power | Issue #5 V2 design contract | `memory/dual_clock.py`, `plane_rotation.py`, `signed_power.py` | matching `test_*.py` files | New V2-owned ablations; finite-horizon approximation only. |
| ZAME6 core/runtime + microbrain | Issue #5 V2 contract | `memory/zame6.py`, `runtime.py`, `microbrain.py` | `test_zame6_integrated.py`, `test_memory_runtime.py`, `test_microbrain.py` | Selected-bank writes, explicit observe/reset lifecycle; not a trained model. |
| MQAR/overwrite/algorithmic generators | Issue #5 V2 contract | `benchmarks/memory_tasks.py` | `test_memory_tasks.py` | Deterministic data/oracles, no model score implied. |
| Top-K expert + MTP | Issue #14 V2 contract | `conditional_compute.py`, `mtp.py` | matching tests | Reference MoE and auxiliary loss; no speculative decoder. |
| Five-symbol / Base-5 / CSD6 | Frozen V1 main same SHA | `quantization.py` | `test_quantization.py` | Separate V1/V2 tie policies; not historical archive support. |
| GroupLiquidLinear / STE / RMSNorm / AddSub | PR #30 head `9ca61fe75cc6b2f21768660aed7bfa15f40d1f28`, branch `feat/group-liquid-linear-ste-and-addsub-reference` | `torch_quantization.py` | `test_torch_quantization.py` | Feature-branch source, not frozen main; reference only. |
| Muon-5Sym | Frozen V1 main same SHA | `muon_5sym.py` | `test_muon_5sym.py` | Optimizer reference; no claimed speed/quality advantage. |
| Reverse SWR / Fisher | Frozen V1 main same SHA | `swr_replay.py` | `test_swr_replay.py` | V2 state ID `qz1-v2-reverse-swr-v1`; rejects legacy state formats. No forgetting-reduction evidence. |
| QMA6 container | New V2 implementation | `qma_v2.py` | `test_qma_v2.py` | Strict JSON/CRC/zlib/Q5/CSD6/FP16 container, no pickle; not historical .qma decoder. |\n| Single-agent 50M cortex + reflex runtime | New V2 implementation | `agent/model_50m.py`, `agent/runtime.py`, `agent/safety.py` | `test_agent_model_50m.py`, `test_agent_safety.py`, `test_agent_runtime.py` | 49,992,266 parameters by test; one runtime agent; untrained. |\n| Episodic case store + surprise selection | New V2 implementation | `agent/episodic_store.py` | `test_agent_episodic_store.py` | SQLite exact O(N*d) reference only; not a 5-TB ANN backend. |

## Merged-PR provenance caution

PRs #20, #23, #24, #25, #27 and #29 used main as their base. PRs #21,
#22, #26, #28 and #30 were stacked on intermediate feature branches. Do not
infer that a merged feature-branch file exists in frozen V1 main.

A component is not a trained model capability until it is integrated with
V2's model/controller and evaluated on held-out tasks.
