# Q-miu QZ1 🫆

**Research architecture:** Q-Mini-LDL (Liquid-Delta-Loop Hybrid)  
**License:** Apache-2.0  
**Status:** Research specification / design phase — not an implemented or trained model

Q-miu QZ1 is the working project name for a proposed research line that studies a five-symbol, base-5 packed Add/Sub weight representation alongside gated delta-rule fast memory and adaptive recurrent depth.

> **Important:** This repository currently contains the research specification and validation plan. It does not yet contain a runnable model implementation, trained checkpoint, inference runtime, verified benchmark results, or a Hugging Face demo. Numerical figures carried over from the supplied Q-Mini report are labelled as reported claims until reproduced from source artifacts and scripts.

## Current scope

- Preserve the supplied Q-Mini five-symbol codebook as a research baseline: `{-1.5, -0.5, 0, +0.5, +1.5}`.
- Specify Group-64 quantization and base-5 packing with explicit metadata and decoding rules.
- Define a gated 2D delta-rule memory update and its stability conditions.
- Evaluate selective recurrent depth rather than assuming extra loops improve every token.
- Treat hybrid GQA, sparse FFNs, MoE, and multi-token prediction as scale-dependent experiments.
- Require reproducible data provenance, archive validation, CPU inference, and held-out evaluation before any performance claims.

## Repository map

| Path | Purpose |
|---|---|
| `docs/FORENSIC_AUDIT.md` | Evidence status, supplied archive claims, arithmetic checks, and unresolved defects |
| `docs/ARCHITECTURE.md` | Mathematical specification for the proposed Q-Mini-LDL components |
| `docs/VALIDATION_AND_ROADMAP.md` | Reproducible tests, ablations, release gates, and staged roadmap |
| `docs/REFERENCES.md` | Research references and the specific claims they support |
| `docs/NUMERICAL_CROSSCHECK.md` | Arithmetic, loss-floor, delta-memory, and compute-claim cross-checks |

## Project principles

1. **Evidence before claims.** A target parameter count is not an instantiated parameter count. A theoretical estimate is not a benchmark.
2. **No silent architecture substitution.** The baseline archive, proposed LDL design, and any later model tiers must have separate versioned configurations.
3. **No silent data reuse.** Every dataset and checkpoint must carry provenance, content hashes, tokenizer identity, and compatibility metadata.
4. **Reproducibility.** Seeds, dependency versions, evaluation splits, hardware, precision, and generation settings must be recorded.
5. **Honest efficiency accounting.** Report packed weight bytes, scales, metadata, activations, caches, and actual measured latency separately.
6. **Apache-2.0 notices.** Keep the license and copyright notices with redistributed source and preserve third-party dataset/model licenses independently.

## Research status

| Workstream | Status |
|---|---|
| Repository and baseline provenance inventory | Started |
| Five-symbol quantizer specification | Drafted |
| Group-64 packed-format specification | Drafted |
| Gated delta memory specification | Drafted |
| Adaptive-depth specification | Drafted |
| Full archive decoder and binary verification | Not started |
| Model implementation | Not started |
| Training pipeline | Not started |
| CPU/GPU runtime | Not started |
| Evaluation and benchmark reproduction | Not started |
| Hugging Face interactive demo | Not started |

## Quick links

- [Forensic audit](docs/FORENSIC_AUDIT.md)
- [Architecture specification](docs/ARCHITECTURE.md)
- [Validation plan and roadmap](docs/VALIDATION_AND_ROADMAP.md)
- [Research references](docs/REFERENCES.md)
- [Numerical cross-check](docs/NUMERICAL_CROSSCHECK.md)

## License

This project is distributed under the Apache License 2.0. See [LICENSE](LICENSE). Dataset and external checkpoint rights are separate; the repository license does not relicense third-party material.
