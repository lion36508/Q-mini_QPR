# QZ1 V2 — Independent model track

**Version:** `0.3.1.dev0`  
**First model:** single-agent QZ1 50M (49,992,266 trainable parameters)  
**Status:** 50M single-agent architecture, UTF-8 byte tokenizer and core runtime implemented; not trained.  
**Python package:** `qz1_v2`

V2 is the new model generation inside this repository. It owns separate model
code, configs, runtime state, tokenizer, training pipeline, checkpoints, tests
and release process. The V1 source is frozen.

## Hard separation wall

- Frozen V1 mirror: `models/QZ1-V1-FROZEN/`
- Frozen V1 archive branch: `archive/qz1-v1-frozen-2026-12-11`
- Frozen V1 source commit: `7b260b805b5f5c874763a0c38fc98fe0fe88fb97`
- V2 development branch: `model/qz1-v2-isolation`
- V2 source namespace: `models/QZ1-V2/src/qz1_v2/`

V2 source does not import V1's `qz1`, `qmini` or `qz1_training` packages.
Install and test independently:

```bash
cd models/QZ1-V2
python -m pip install -e ".[test]"
python -m pytest -q
```

## First model: one 50M agent

The first and only runtime agent in this phase is a **50M-class model**.
The default recurrent cortex is measured at **49,992,266 trainable
parameters**, with 16 causal Delta-memory blocks, width 512, eight memory
heads, 272 byte-level/structural token IDs, sensory/vitals adapters and
typed action/value/uncertainty heads.

The agent processing order is:
1. hard-coded safety reflex checks before neural processing;
2. resource/homeostasis and bounded compute monitoring;
3. verified one-shot threat association (non-gradient, correctable);
4. the learned 50M recurrent cortex;
5. opt-in episodic experience storage;
6. explicitly launched surprise-ranked offline replay selection.

There is **no multi-agent scheduler, no 16-agent runtime and no second model**
in this phase. Training batch rows are examples, not separate agents.
Additional agents will be considered only after the single-agent model is
trained, evaluated and a concrete use case requires them.

See [Single-Agent 50M Architecture](docs/SINGLE_AGENT_50M_ARCHITECTURE.md). The 272-ID tokenizer maps 256 literal UTF-8 bytes plus 16 reserved structural IDs.

## Implemented V2 research components

- SingleAgent50MCortex: 49,992,266-parameter recurrent Delta backbone with
  causal outputs, EOS reset, caller-owned state continuation and action heads.
- InstinctReflex, HomeostasisMonitor and OneShotThreatMemory.
- SQLite episodic-memory correctness backend with exact cosine retrieval and
  top-prediction-error replay selection.
- Causal affine scan and Delta recurrence boundary/EOS/chunk/gradient tests.
- Exact integer/Fraction ALU and constrained fail-closed arithmetic parser.
- ZAME6 memory primitives, deterministic memory task generators, Top-K expert
  FFN and auxiliary MTP reference heads.
- Five-symbol quantization, Base-5/CSD6, GroupLiquidLinear/STE, RMSNorm,
  Add/Sub reference, Muon-5Sym, SWR/Fisher and QMA6 reference.

## Storage boundary

The SQLite store is a small-scale correctness backend with O(N*d) exact search.
It is not a 5-TB millisecond vector index. Large deployments need a separate
ANN index, object storage and local cache. Google Drive is suitable for
bulk storage/backup, not hot nearest-neighbour retrieval.

## Not yet complete

This architecture is **untrained**. V2 still needs a production tokenizer
contract, approved licensed data manifest, deterministic sampler and trainer,
strict checkpoint resume, actual training, held-out language/memory/agent
evaluation and performance measurements. Surprise selection does not itself
run training. No 10–15x speedup, 0.1ms response, human-like fear equivalence,
or 5-TB millisecond search is claimed.

Designed, unit-tested, integrated, trained, benchmarked and deployed are
separate maturity stages.
