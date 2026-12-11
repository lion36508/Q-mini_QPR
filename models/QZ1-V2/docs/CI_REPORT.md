# QZ1 V2 CI report

## Latest validated commit

`6c2f8664be08980a41b8b671009e55e23b64348a`

V2-only GitHub Actions:
- Run #73: https://github.com/lion36508/Q-mini_QPR/actions/runs/48788814022
- Duplicate matrix run #72: https://github.com/lion36508/Q-mini_QPR/actions/runs/48788805625
- General repository CI: https://github.com/lion36508/Q-mini_QPR/actions/runs/48788814138

| Python | Result | Tests |
|---|---|---:|
| 3.10 | success | 193 passed |
| 3.11 | success | 193 passed |
| 3.12 | success | 193 passed |
| 3.13 | success | 193 passed |

The suite covers recurrence/EOS/chunk/gradient parity, exact ALU, memory
caches, integrated ZAME6 and reset lifecycle, dual-clock/plane rotation,
rank-16 microbrain, deterministic benchmark generators, Top-K expert routing,
MTP masking, quantization/Base-5/CSD6, GroupLiquidLinear, Muon-5Sym,
reverse-SWR/Fisher state validation and QMA6 round-trip/corruption tests.
No NumPy initialization warning was reported.

This confirms tested research components on four Python versions. It does
not demonstrate a trained language model, reasoning quality, memory gains,
continual-learning benefits, low-bit production inference, multiplier-free
hardware, GPU/TPU speedup or 4GB phone deployment.
