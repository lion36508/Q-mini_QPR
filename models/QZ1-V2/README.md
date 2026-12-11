# QZ1 V2 — Independent model track

**Version:** `2.0.0-dev`  
**Status:** V1 frozen; V2 namespace, Delta/affine-scan correctness port and first memory primitives are committed. V2 CI passed Python 3.10–3.13 (16 tests per version on commit 6e4c795). The exact ALU/parser and first three bounded-memory primitives are now ported; CI for this expanded suite is pending. Full V2 architecture and training are still in progress.  
**Python package namespace:** `qz1_v2`

QZ1 V2 is the new model track in this repository. It may study and selectively
port ideas from the frozen V1 snapshot, but it owns its model code, configs,
runtime state, tokenizer contract, training pipeline, checkpoints, tests and
release process.

## Hard separation wall

- Frozen V1 source mirror: `../QZ1-V1-FROZEN/`
- Frozen V1 source branch: `archive/qz1-v1-frozen-2026-12-11`
- V2 development branch: `model/qz1-v2-isolation`
- V2 implementation root: `src/qz1_v2/`
- V2 tests: `tests/`
- V2 configuration/contracts: `configs/` and `docs/`

V2 code must not import `qz1`, `qmini`, or `qz1_training` from the
legacy repository root. The new Python package is installed independently
from this directory with `python -m pip install -e .`.

The V1 root files remain in the repository for compatibility. New V2 code
must be added under this directory, not mixed into the legacy root packages.

## Reuse policy

V1 is a research reference, not a dependency. For every technology selected
for V2, record: original V1 path, source commit, mathematical/interface
contract, reason for reuse or redesign, independent V2 implementation path,
and a V2 test. Do not copy every component blindly: retain, replace or omit
components based on correctness, ablation results, measured quality, latency,
memory and training stability.

## Current completion

- [x] Exact V1 commit identified and preserved on an archive branch.
- [x] Complete tracked V1 repository tree mirrored under the frozen folder.
- [x] Independent V2 package namespace scaffolded.
- [ ] V2 architecture specification and parameter budget.
- [ ] V2 tokenizer/data/checkpoint contracts.
- [x] First V2-owned affine-scan and Delta-recurrence correctness implementation/tests.
- [x] Independent exact integer/Fraction scratchpad and bounded arithmetic prompt parser.
- [x] Sparse-bank Delta, fixed-capacity Hopfield and exact N-gram copy-cache reference primitives with V2-owned tests.
- [ ] Full V2 model architecture and independent model tests.
- [ ] V2 trainer, reproducible training, and held-out evaluation.
- [ ] Baseline comparison and release gate.

No V2 neural model, initialized weights, training run, or trained checkpoint is created yet. The ALU parser supports only a deliberately narrow arithmetic grammar; the memory caches are independent primitives and are not yet integrated into a trained model or proven to improve held-out quality.
