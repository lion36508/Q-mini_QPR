# QZ1 V2 — Independent model track

**Version:** `2.0.0-dev`  
**Status:** isolated research implementation; not yet a trained language model.  
**Python package:** `qz1_v2`

V2 is a new model generation inside this repository. It selectively studies V1
technology, but owns separate model code, configs, runtime state, tokenizer,
training pipeline, checkpoints, tests and release process.

## Hard separation wall

- Frozen V1 mirror: `models/QZ1-V1-FROZEN/`
- Frozen V1 archive branch: `archive/qz1-v1-frozen-2026-12-11`
- Frozen V1 commit: `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`
- V2 branch: `model/qz1-v2-isolation`
- V2 source: `models/QZ1-V2/src/qz1_v2/`

V2 runtime code does not import legacy `qz1`, `qmini` or
`qz1_training`. Install and test independently:

```bash
cd models/QZ1-V2
python -m pip install -e ".[test]"
python -m pytest -q
```

## Implemented V2 research components

- Causal Delta/affine recurrence, EOS resets, arbitrary chunk continuation
  and gradient parity tests.
- Exact integer/Fraction ALU and constrained fail-closed arithmetic parser.
- Sparse-bank memory, Hopfield and N-gram caches, per-stream reset runtime.
- ZAME6 multi-bank Delta core with Top-K routing, dual-clock retention,
  rank-2 plane rotation, signed-power and optional rank-16 fast memory.
- Deterministic MQAR, dynamic overwrite, Parity, Mod-3 and S5 task generators.
- Point-wise Top-K expert FFN and auxiliary MTP heads.
- Versioned five-symbol quantizer, Base-5/CSD6 codecs, GroupLiquidLinear/STE,
  RMSNorm and Add/Sub reference.
- Muon-5Sym, reverse-SWR/Fisher reference and QMA6 V2 binary writer/reader.

## CI

V2-only CI passed **197 tests each** on Python 3.10, 3.11, 3.12 and 3.13 at
code commit `fb11efc9528b9f6c5483b9c93e961952380ccd12` (run #81). See
`docs/CI_REPORT.md`. For issue severity, root causes and implementation order,
see [the evidence-first issue triage](docs/ISSUE_TRIAGE.md).

## Not yet complete

There is no V2 language model backbone, tokenizer/data manifest, approved
training corpus, trainer, trained checkpoint or held-out assistant-quality
report. The memory generators have not yet produced multi-seed model scores.
QMA6 is a new format, not a historical `.qma` decoder; quantization and
Add/Sub code are reference paths, not a hardware kernel. No GPU/TPU fused scan,
ARM/NEON runtime or measured 4GB phone memory/latency/thermal/energy result
exists yet.

Designed, ported, unit-tested, integrated, trained, benchmarked and deployed
are separate maturity stages. V2 currently consists of tested research
components, not a trained AI assistant.
