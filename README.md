# Q-miu QZ1 🫆

**Research architecture:** Q-Mini-LDL (Liquid-Delta-Loop Hybrid)  
**License:** Apache-2.0  
**Status:** Early research-engineering implementation — reference kernels only

Q-miu QZ1 is an open research-engineering project. Its Q-Mini-LDL track studies a five-symbol, base-5 packed Add/Sub weight representation alongside gated delta-rule fast memory and adaptive recurrent depth. The long-term objective is a reproducible, CPU-first model/runtime and developer playground—not an unsupported claim of beating frontier models.

> **Important:** This repository now contains an installable Python reference package for a limited set of mathematical primitives. It is not a complete language model, and it does not contain trained weights, a tokenizer, training pipeline, generation runtime, or verified benchmark results. The historical .qma archive format remains unverified. The new base-5 reference codec must not be treated as a legacy archive decoder.

## Current scope

- Preserve the supplied Q-Mini five-symbol codebook as a research baseline: {-1.5, -0.5, 0, +0.5, +1.5}.
- Specify Group-64 quantization and base-5 packing with explicit metadata and decoding rules.
- Define a gated 2D delta-rule fast-memory update and its stability conditions.
- Evaluate selective recurrent depth rather than assuming extra loops improve every token.
- Treat hybrid GQA, sparse FFNs, MoE, and multi-token prediction as scale-dependent experiments.
- Require reproducible data provenance, archive validation, CPU inference, and held-out evaluation before any performance claims.

## Executable reference foundation

The first implementation milestone adds:
- deterministic five-symbol quantization with Group-N scaling;
- a strict base-5 reference packer/unpacker;
- a sequential 2D gated delta-memory reference kernel;
- unit tests and a Python 3.10–3.13 GitHub Actions test matrix.

Install and test from the repository root:

~~~bash
python -m pip install --no-deps .
python -m unittest discover -s tests -v
~~~

Minimal use:

~~~python
from qz1 import pack_base5, unpack_base5, quantize_groupwise, dequantize_groupwise

ids = (0, 1, 2, 3, 4)
packed = pack_base5(ids)
assert unpack_base5(packed, len(ids)) == ids

quantized = quantize_groupwise([0.1, -0.2, 0.3])
reconstructed = dequantize_groupwise(quantized)
~~~

See the [implementation status and compatibility boundary](docs/IMPLEMENTATION_STATUS.md) before using any codec output. The new reference mapping is not verified against the old QMA file.

## Repository map

| Path | Purpose |
|---|---|
| src/qz1/ | Executable mathematical reference kernels |
| tests/ | Automated unit and boundary tests |
| .github/workflows/ci.yml | Python test/install matrix |
| docs/IMPLEMENTATION_STATUS.md | What is implemented and what remains blocked |
| docs/FORENSIC_AUDIT.md | Evidence status, supplied archive claims, unresolved defects |
| docs/ARCHITECTURE.md | Mathematical specification for proposed Q-Mini-LDL components |
| docs/VALIDATION_AND_ROADMAP.md | Reproducible tests, ablations, release gates and staged roadmap |
| docs/REFERENCES.md | Research references and the claims they support |
| docs/NUMERICAL_CROSSCHECK.md | Arithmetic, loss-floor, delta-memory and compute-claim checks |
| docs/PROJECT_CHARTER.md | Mission, users, objectives, scope and success criteria |
| docs/SYSTEM_SPECIFICATION.md | System components, inference/training lifecycle and interfaces |
| docs/ENGINEERING_BACKLOG.md | Work packages, dependencies and acceptance criteria |
| docs/RESEARCH_METHOD.md | Controlled experiments, baselines, metrics and reporting |
| docs/DATA_AND_LICENSE_POLICY.md | Dataset admission, privacy, provenance and licensing |
| docs/ENVIRONMENT_AND_DEPENDENCIES.md | CPU/GPU/demo environments and dependency policy |
| docs/DECISION_LOG.md | Architecture and compatibility decisions |
| docs/RELEASE_PLAN.md | Staged baseline, Nano, Edge and public release gates |
| CONTRIBUTING.md | Contributor workflow and evidence requirements |
| SECURITY.md | Security reporting and runtime/data safety controls |

## Project principles

1. **Evidence before claims.** A target parameter count is not an instantiated parameter count. A theoretical estimate is not a benchmark.
2. **No silent architecture substitution.** The baseline archive, proposed LDL design, and any later model tiers must have separate versioned configurations.
3. **No silent data reuse.** Every dataset and checkpoint must carry provenance, content hashes, tokenizer identity, and compatibility metadata.
4. **Reproducibility.** Seeds, dependency versions, evaluation splits, hardware, precision, and generation settings must be recorded.
5. **Honest efficiency accounting.** Report packed weight bytes, scales, metadata, activations, caches, and measured latency separately.
6. **Apache-2.0 notices.** Keep the license and copyright notices with redistributed source and preserve third-party dataset/model licenses independently.

## Research and implementation status

| Workstream | Status |
|---|---|
| Repository/project governance | Implemented |
| Five-symbol reference quantizer | Implemented; baseline compatibility unverified |
| Base-5 reference packer/unpacker | Implemented; legacy archive compatibility unverified |
| Sequential 2D delta-memory reference | Implemented; framework parity pending |
| Automated Python tests and CI | Added; first remote CI result pending |
| Historical QMA decoder and source recovery | Blocked on verified source/artifact format |
| Tokenizer and language-model graph | Not implemented |
| Training/checkpoint pipeline | Not implemented |
| CPU/GPU generation runtime | Not implemented |
| Evaluation and benchmark reproduction | Not implemented |
| Hugging Face interactive demo | Not implemented |

## Start here

New contributors should read the [project charter](docs/PROJECT_CHARTER.md), then the [system specification](docs/SYSTEM_SPECIFICATION.md), [architecture](docs/ARCHITECTURE.md), [implementation status](docs/IMPLEMENTATION_STATUS.md), and [engineering backlog](docs/ENGINEERING_BACKLOG.md).

## Quick links

- [Project charter](docs/PROJECT_CHARTER.md)
- [System specification](docs/SYSTEM_SPECIFICATION.md)
- [Engineering backlog](docs/ENGINEERING_BACKLOG.md)
- [Research method](docs/RESEARCH_METHOD.md)
- [Release plan](docs/RELEASE_PLAN.md)
- [Implementation status](docs/IMPLEMENTATION_STATUS.md)
- [Data and license policy](docs/DATA_AND_LICENSE_POLICY.md)
- [Environment and dependencies](docs/ENVIRONMENT_AND_DEPENDENCIES.md)
- [Architecture decision log](docs/DECISION_LOG.md)
- [Contribution guide](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Forensic audit](docs/FORENSIC_AUDIT.md)
- [Architecture specification](docs/ARCHITECTURE.md)
- [Validation plan and roadmap](docs/VALIDATION_AND_ROADMAP.md)
- [Research references](docs/REFERENCES.md)
- [Numerical cross-check](docs/NUMERICAL_CROSSCHECK.md)

## License

This project is distributed under the Apache License 2.0. See LICENSE. Dataset and external checkpoint rights are separate; the repository license does not relicense third-party material.
