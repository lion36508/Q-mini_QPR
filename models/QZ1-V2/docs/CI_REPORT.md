# QZ1 V2 CI report

## Latest fully validated V2 code commit

`fb11efc9528b9f6c5483b9c93e961952380ccd12`

V2-only GitHub Actions:
- Run #81: https://github.com/lion36508/Q-mini_QPR/actions/runs/48793041448

| Python | Result | Tests |
|---|---|---:|
| 3.10 | success | 197 passed |
| 3.11 | success | 197 passed |
| 3.12 | success | 197 passed |
| 3.13 | success | 197 passed |

The expanded suite covers recurrence/EOS/chunk/gradient parity, exact ALU,
memory caches, integrated ZAME6 and reset lifecycle, dual-clock/plane
rotation, rank-16 microbrain, deterministic benchmark generators, Top-K
expert routing, MTP masking/loss aggregation, quantization/Base-5/CSD6,
GroupLiquidLinear, Muon-5Sym, reverse-SWR/Fisher state validation and QMA6
round-trip/corruption tests.

### Regression history

Run #79 exposed two test failures:
- the no-valid-horizon MTP test did not set `requires_grad=True` on its
  hidden input even though it then checked that gradient;
- the dynamic-overwrite test incorrectly required all historical hot-key
  values to be globally unique. The generator contract is stricter than a
  repeated write but does not require global uniqueness: each new write must
  differ from the immediately previous hot-key value.

The test fixture and assertion were corrected in commit
`fb11efc9528b9f6c5483b9c93e961952380ccd12`. Run #81 passed all four jobs.

## Earlier validation checkpoint

Commit `6c2f8664be08980a41b8b671009e55e23b64348a`, run #73, passed 193 tests
on each supported Python version. Run #81 is the newer expanded suite and
supersedes that count.

## Scope of this evidence

This confirms tested V2 research components on four Python versions. It does
not demonstrate a trained language model, reasoning quality, memory gains,
continual-learning benefits, low-bit production inference, multiplier-free
hardware, GPU/TPU speedup or 4GB phone deployment. The current V2 branch
contains code after the PR #48 merge and is not identical to `main`.
