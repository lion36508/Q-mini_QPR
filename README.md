# Q-miu QZ1 🫆

> ## ⚠️ Training status — read this first
>
> **This model is only ~19% trained. ~81% of its training is still remaining** (estimate against the ~1.06B-token guideline for its size). We could not train it further because of **GPU and resource problems** — only free Kaggle GPU sessions were available, no larger GPU and no paid compute.
>
> **🤗 Model (Hugging Face):** https://huggingface.co/bikashkalita0rrr/QZ1-40M-Advanced-197M
> **▶️ Test / chat with the model live:** https://huggingface.co/spaces/bikashkalita0rrr/QZ1-40M-Advanced-197M
>
> Published checkpoint: SWA, 197M tokens (the training run reached 270M; that later checkpoint is not published). Undertrained — every shortcoming is stated honestly in the model card. Fully open source, Apache License 2.0.

**Research architecture:** Q-Mini-LDL (Liquid-Delta-Loop Hybrid)  
**License:** Apache-2.0  
**Status:** Pre-alpha executable v4 foundation — attention-free causal core, exact ALU, recurrent generation, resumable trainer, tokenizer and trace-loader components

Q-miu QZ1 is an open research-engineering project. Its Q-Mini-LDL track studies a five-symbol, base-5 packed Add/Sub weight representation alongside gated delta-rule fast memory and adaptive recurrent depth. The long-term objective is a reproducible, CPU-first general-purpose AI model/runtime—not an unsupported claim of beating frontier models.

> **Important:** This repository contains an executable but untrained attention-free model/runtime and research engineering components. No trained checkpoint, pretrained weights, project training corpus, validated performance benchmark, or production release is included. The tokenizer must be trained on a properly licensed corpus, and cognitive action/ALU traces must be verified before training. The historical .qma archive format remains unverified; the new base-5 codec is not a legacy archive decoder.

## Current scope

- Preserve the supplied Q-Mini five-symbol codebook as a research baseline: {-1.5, -0.5, 0, +0.5, +1.5}.
- Specify Group-64 quantization and base-5 packing with explicit metadata and decoding rules.
- Implement baseline gated delta-rule memory and an experimental Cayley-Delta transport variant.
- Trainable model blocks use content-conditioned 2x2 Cayley rotations, bounded per-head gates, recurrent fast memory, and a position-wise SwiGLU path.
- Keep Q-Mini-LDL attention-free: no Transformer self-attention is part of this model track.
- Develop a shared recurrent core; adaptive latent-depth control is currently a bounded controller prototype, not a learned Active Inference system.
- Evaluate the architecture across language, code, mathematics, time-series, audio, and algorithmic tasks; these are target domains, not demonstrated capabilities.
- Require reproducible data provenance, archive validation, CPU inference, and held-out evaluation before performance claims.

## Executable reference foundation

Current implementation milestones:
- deterministic five-symbol quantization with Group-N scaling;
- strict base-5 reference packer/unpacker;
- sequential 2D gated delta-memory reference kernel;
- dense Cayley rotation and Cayley-Delta correctness references;
- optional PyTorch `BlockCayleyDeltaMemory`, `QMiniLDLBlock`, and `QMiniLDLForCausalLM`;
- v4 THINK/CALL_ALU/EMIT controller, exact scratchpad, and beta=1 ALU-result memory injection;
- optional P=4 log-spaced multi-pole memory branch with separate recurrent states;
- optional `SparseBankDeltaMemory` top-k event-frozen bank reference (standalone research module; not yet wired into the baseline);
- AdamW trainer with gradient accumulation and strict atomic checkpoints;
- recurrent autoregressive generation with optional typed ALU calls;
- optional Hugging Face byte-level BPE and indexed JSONL execution-trace dataset;
- unit tests, PyTorch gradient/causality tests, tokenizer tests, and CPU CI.

Install and test from the repository root:

~~~bash
python -m pip install --no-deps .
python -m unittest discover -s tests -v

# Optional differentiable PyTorch model layer
python -m pip install '.[torch]'

# Optional tokenizer package
python -m pip install '.[tokenizers]'
~~~

Minimal use:

~~~python
from qz1 import cayley_delta_update, cayley_rotation

omega = ((0.0, -0.8), (0.8, 0.0))
rotation = cayley_rotation(omega)

state = ((0.0, 0.0),)
key = (1.0, 0.0)
value = (2.0,)
next_state = cayley_delta_update(
    state, key, value, omega, alpha=0.95, beta=1.0
)
~~~

Optional trainable block usage:

~~~python
import torch
from qz1.model_block import QMiniLDLBlock

block = QMiniLDLBlock(model_dim=128, num_heads=4, key_dim=32, value_dim=32)
hidden = torch.randn(2, 16, 128)
next_hidden, fast_state = block(hidden, return_state=True)
~~~

Causal model usage:

~~~python
import torch
from qz1.language_model import QMiniLDLForCausalLM

model = QMiniLDLForCausalLM(
    vocab_size=264, model_dim=128, num_layers=2,
    num_heads=4, key_dim=32, value_dim=32,
)
input_ids = torch.randint(0, 264, (2, 32))
result = model(input_ids, labels=input_ids, return_states=True)
result.loss.backward()
~~~

The model shifts labels internally by one token. The example uses random IDs
only to illustrate tensor/API usage; it is not a training dataset.

See the [Q-Mini-LDL v4 runtime contract](docs/QMINI_LDL_V4.md), [trace data format](docs/DATA_FORMAT.md), [Cayley-Delta contract](docs/CAYLEY_DELTA.md), [causal model graph](docs/MODEL_GRAPH.md), and [implementation status](docs/IMPLEMENTATION_STATUS.md). The new reference mapping is not verified against the old QMA file.

## QZ1-CGCM unified Contact-Gauge Cognitive Manifold

The optional PyTorch module `qz1.qz1_unified_manifold` composes the existing
QMiniLDLV4 causal core and exact runtime with Cayley multi-pole memory,
means-ends planning, pyramidal dendrite, Kuramoto phase binding,
edge-specific cellular-sheaf consistency, contact-flow refinement,
neuromodulation, ACC conflict monitoring, and explicit SWR/Fisher sleep tools.
The original QMiniLDLV4 model and checkpoint path remain unchanged.

```python
from qz1.qz1_unified_manifold import QZ1CGCMConfig, QZ1UnifiedManifoldLM
from qz1.v4 import QMiniLDLV4Config

base = QMiniLDLV4Config(
    vocab_size=tokenizer_vocab_size,  # exact size of the trained tokenizer
    model_dim=128,
    num_layers=2,
    num_heads=4,
    key_dim=32,
    value_dim=32,
)
model = QZ1UnifiedManifoldLM(
    QZ1CGCMConfig(base=base, multipole_count=4)
)
output = model(input_ids, labels=input_ids, return_states=True)
output.joint_loss.backward()
```

Install the optional model dependency with `python -m pip install '.[torch]'`.
See [the QZ1-CGCM model and mathematical contract](docs/QZ1_CGCM.md).
CGCM remains an experimental, untrained research architecture; the README's
existing corpus, tokenizer and held-out evaluation requirements still apply.

## Phase 2 language training (separate adapter)

An opt-in `qmini.bridge.LanguageBridgeTrainer` trains next-token prediction
over the standalone Brain's returned latent state. It carries recurrent state
across chronological chunks, detaches that state at each TBPTT boundary, masks
conversation resets, and includes next-token targets across chunk boundaries.
The first version deliberately rejects padded batches; length-bucket examples
rather than allowing padding to contaminate recurrent memory.

This is only Stage 1 of the proposed four-stage curriculum. It freezes the
motor, executive, ACC and ALU-controller heads and requires neuromodulation,
multi-pole, topological and contact switches to be off. Supervised ALU traces,
verified rejection sampling, and end-to-end sleep scheduling remain separate
follow-on work. See
[the four-stage QZ1 training plan](docs/FOUR_STAGE_TRAINING_PLAN.md).

## Integrated 40M Brain + Internal Memory model

The `qz1.brain_memory_40m.QZ1BrainMemory40M` target integrates the causal recurrent Brain, trainable Block-Cayley-Delta memory, language head, cognitive controller, and exact-number encoder into one approximately 40M-parameter model. Its runtime fast state is explicit and caller-owned; reset it between independent conversations. The Environment remains external.

`scripts/build_qz1_40m_package.py` initializes and packages the model on **CPU only**. The model package contains no trainer, optimizer, dataset, training status or training checkpoints. See [the 40M model/training guide](docs/QZ1_BRAIN_MEMORY_40M.md).

## 40M model and separate PyTorch training system

The model/runtime code lives in `src/qz1/`. Its one-way-separated Stage-1 training package lives in `src/qz1_training/`: the trainer imports the model, while the model never imports the trainer. Initialize a separate workspace with `scripts/init_qz1_40m_training_workspace.py`; training data, optimizer checkpoints, validation reports and exported inference weights stay there. The Stage-1 trainer is CPU-only FP32 and rejects data without approved provenance, license and SHA-256 metadata.

The optional `scripts/import_oasst1_english.py` data importer pulls the official Apache-2.0 OpenAssistant OASST1 dataset at a pinned revision, filters to reviewed English, non-synthetic, non-deleted and PII/safety-clean messages, rebuilds full conversation paths, and writes train/validation JSONL only inside the training workspace. Install `.[data-import]`; use `--approve` only after reviewing the import report. See [the OASST1 and CPU training instructions](docs/QZ1_BRAIN_MEMORY_40M.md).

The `scripts/chat_qz1_40m.py` CLI loads only a weights-only model export from the training workspace, not the optimizer/RNG checkpoint. It prefers validated weights and blocks the step-zero random initialization unless an explicit smoke-test flag is supplied.

The separate training package also contains the next stages: `qz1_training.alu_traces` verifies each Stage-2 ALU event with both ExactScratchpad and a Python integer/Fraction oracle; `QZ1CognitiveTraceTrainer` trains controller heads and teacher-forces the verified numeric result into memory; `bounded_verified_rejection_sample` enforces a 4–8 candidate budget and an independent verifier; and `QZ1SleepConsolidator` performs explicit CPU replay updates with disjoint anchors and full rollback. Stage 3 still needs a model-native structured trajectory generator, and Stage 4 requires a caller-managed replay/anchor schedule.

The default 40M checkpoint is an initialization, not a trained assistant. No approved conversation or cognitive-trace corpus or completed training run is currently included; model quality must be established with real licensed English data and held-out evaluation. See [the 40M four-stage training gates](docs/FOUR_STAGE_TRAINING_PLAN.md).
## QZ1 adaptive AI runtime: event goals, memory and correction capture

The optional CPU chat wrapper in `scripts/chat_qz1_agent.py` attaches the existing 40M Brain to an event-triggered AI goal engine and an opt-in append-only memory log. The goal engine prioritizes the user's active task, truthfulness, relevant experience, correction review and resource limits. Its hard boundaries reject biological survival/reproduction drives, shutdown resistance, self-replication and action outside authorization.

Long-term memory is stored separately from model and training artifacts. User corrections remain pending until inspected and explicitly confirmed; pending corrections are not recalled as trusted memory. `/export-learning` exports only confirmed corrections into a messages-only JSONL file with a SHA-256 sidecar marked pending manual review. Export does not approve training data or change model weights. See [the QZ1 adaptive agent runtime guide](docs/QZ1_AGENT_RUNTIME.md).

## Phase 1 standalone non-verbal Brain

The separate `qmini` package provides a numeric Sensory/Motor socket and
`QZ1CognitiveBrain` without importing an environment, simulator, tokenizer,
or language-model head. Its predictive objective aligns each timestep with
the next observation and next vitals, masks episode boundaries and padding,
and can be optimized from sensory-only sequences with
`qmini.training.BrainPredictiveTrainer`.

This is an untrained research component: predictive training does not by
itself teach useful motor actions or ALU decisions. The optional
`LanguageBridge` remains separate and disabled for Phase 1. See the
[Phase 1 standalone Brain contract](docs/PHASE1_STANDALONE_BRAIN.md) for
interfaces, reset/state semantics, training limits, and required evidence.

## Unified Brain + Language model

The opt-in `qz1.unified.QZ1UnifiedModel` composes the standalone numerical
`qmini.QZ1CognitiveBrain` and the approximately 40M-parameter
`QZ1BrainMemory40M` in one trainable computation graph. Learned projections
exchange aligned latent context in both directions before the recurrent
language blocks. The original model packages remain independently usable, and
the standalone Brain still has no tokenizer or language-model dependency.
The unified model requires paired text and numeric sequences with the same
batch/time alignment; it does not invent timestamps or experience data.
Its parameter count is greater than 40M and must be measured after build.
See [the QZ1 unified model contract](docs/QZ1_UNIFIED_MODEL.md).

This is an experimental architecture addition, not a trained merged
checkpoint. Existing 40M weights and any future Phase-1 Brain weights must be
loaded into their matching submodules only after strict config and checkpoint
validation. Unified weights and cross-modal projections still require training
and held-out evaluation.

## Tokenizer and training traces

`QMiniLDLTokenizer` trains a byte-level BPE from a local iterator. It loads no pretrained vocabulary or remote model. The actual trained vocabulary size must be passed to `QMiniLDLV4Config` (including `QMiniLDLV4Config.nano_10m(vocab_size=...)`). ByteLevel maps input into a fixed 256-byte alphabet and can represent multilingual UTF-8 text without a Unicode-sized initial alphabet. See the [Hugging Face Tokenizers component documentation](https://huggingface.co/docs/tokenizers/main/en/components).

`QMiniLDLTraceDataset` reads indexed JSONL records with token-aligned THINK/CALL_ALU/EMIT actions, opcode/register IDs, and optional masked uncertainty/residual targets. It validates operand arity and register bounds; it does not invent execution traces from plain text. The project does not bundle a corpus.

## Q-Mini-LDL v4 cognitive runtime

The v4 slice adds an optional power-law-inspired P-pole memory bank (`power_law_poles=4`) alongside, not in place of, the existing Cayley-Delta memory. It has separate caller-owned recurrent states and a float32 contraction floor. The finite exponential mixture approximates a long-tail memory over a bounded rate interval; it is not an exact t^-gamma kernel. The v4 slice also adds an exact standard-library scratchpad and a typed ALU protocol. The optional PyTorch model predicts THINK, CALL_ALU, or EMIT and learns those actions from token-aligned execution traces. Low-confidence commands fail closed to THINK. The scratchpad executes only a closed opcode set; it does not evaluate generated code. Exact ALU integer/rational results can be encoded as digit features and injected into every recurrent layer using a beta=1 exact-write update. The autoregressive generator carries recurrent memory across tokens and can dispatch typed ALU calls into that memory bridge. The resumable AdamW trainer supports gradient accumulation and atomic, fingerprint-checked checkpoints; there is no hidden maximum training-step limit. See [the v4 runtime contract](docs/QMINI_LDL_V4.md) for limits and remaining integration work.

## Repository map

| Path | Purpose |
|---|---|
| src/qz1/ | Executable mathematical reference kernels |
| src/qz1/powerlaw_memory.py | Bounded log-spaced multi-pole exponential-memory bank |
| src/qz1/sparse_bank_memory.py | Top-k event-frozen delta-memory banks; inactive banks do not decay |
| src/qz1/exact_number.py | Pure-Python canonical exact integer/rational digit records |
| src/qz1/numeric.py | Optional learned digit encoder for exact ALU results |
| src/qz1/generation.py | Autoregressive generation with recurrent-state continuation and optional ALU dispatch |
| src/qz1/tokenizer.py | Train-from-scratch ByteLevel-BPE tokenizer (optional dependency) |
| src/qz1/data.py | Indexed JSONL execution-trace dataset and masked collator |
| src/qz1/scratchpad.py | Exact register scratchpad and deterministic arithmetic/logic ALU |
| src/qz1/agenda.py | Epistemic agenda scheduler |
| src/qz1/cognitive.py | Cognitive control heads and bounded hysteresis halting |
| src/qz1/cognitive_training.py | Supervised action/opcode/register and uncertainty/residual objectives |
| src/qz1/v4.py | Attention-free Q-Mini-LDL v4 model wrapper and Nano configuration |
| src/qz1/runtime.py | Typed ALU dispatch and internal agenda runtime |
| src/qz1/agent_runtime_40m.py | Event-triggered AI drives, opt-in episodic memory and verified correction capture/export |
| scripts/chat_qz1_agent.py | CPU chat wrapper for the same 40M Brain with persistent user-controlled memory |
| src/qz1/qz1_unified_manifold.py | QZ1-CGCM unified cognitive-manifold model (optional PyTorch) |
| src/qz1/training.py | Gradient accumulation, optimizer/scheduler, atomic strict-resume checkpoints |
| tests/ | Automated unit and boundary tests |
| .github/workflows/ci.yml | Python test/install matrix |
| docs/CAYLEY_DELTA.md | Dense Cayley-Delta equations, invariants, limits, and test protocol |
| docs/TORCH_MODEL_LAYER.md | Trainable block-Cayley memory and attention-free model block |
| docs/MODEL_GRAPH.md | Token IDs to logits causal-model graph and training contract |
| docs/QZ1_CGCM.md | QZ1-CGCM unified model, component graph and mathematical contract |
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
| Cayley-Delta dense reference | Implemented; correctness oracle, not production kernel |
| Differentiable block-Cayley memory | Implemented in v0.3.0; CPU PyTorch tests pass, accelerator profiling pending |
| Attention-free QMiniLDLBlock | Implemented as an experimental trainable block |
| QMiniLDLForCausalLM | Implemented as a configurable causal forward graph with shifted next-token loss; no tokenizer or trained checkpoint |
| Automated Python tests and CI | Added; see latest workflow run |
| Historical QMA decoder and source recovery | Blocked on verified source/artifact format |
| Tokenizer and trained general-purpose model | Not implemented; a configurable causal model graph is now available |
| Training/checkpoint pipeline | Not implemented |
| CPU/GPU generation runtime | Not implemented |
| Cross-domain evaluation and benchmarks | Not implemented |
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
- [Cayley-Delta contract](docs/CAYLEY_DELTA.md)
- [PyTorch model layer](docs/TORCH_MODEL_LAYER.md)
- [Causal model graph](docs/MODEL_GRAPH.md)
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

