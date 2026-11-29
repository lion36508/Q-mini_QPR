# Q-miu QZ1 — Project Charter

**Architecture research track:** Q-Mini-LDL (Liquid-Delta-Loop Hybrid)  
**Project type:** Open-source ML systems and architecture research  
**License:** Apache-2.0 for original code and documentation; external artifacts retain their own terms  
**Status:** Research-definition phase; not a trained or deployable model

## 1. Executive purpose

Q-miu QZ1 investigates whether a compact language-model architecture can combine:

1. a five-symbol Add/Sub weight representation with compact base-5 storage;
2. group-wise scales that reduce quantization damage in heterogeneous weight matrices;
3. an online 2D gated delta-rule memory for context-dependent key/value updates;
4. recurrent latent refinement with a learned, selective halting policy;
5. sparse feed-forward computation in an explicitly attention-free recurrent/delta model graph.

The project is not founded on the assumption that these ideas are automatically superior to Transformers. Its purpose is to implement, measure, reproduce, and publish the trade-offs honestly.

## 2. Why this project exists

The supplied Q-Mini report identifies several specific questions:

- Can the five-symbol codebook {-1.5, -0.5, 0, +0.5, +1.5} preserve useful weight information at a compact storage budget?
- Does Group-64 scaling reduce channel-wise quantization damage compared with the reported per-tensor scale?
- Does a 2D delta-rule state improve overwrite and associative retrieval compared with an additive or positive-diagonal state?
- Can a shared recurrent core spend additional compute only on hard tokens without harming easy-token predictions?
- Do structured recurrent-memory variants and sparse FFN gates provide a measurable benefit at matched compute?
- Can the full system run reproducibly on a CPU before optional accelerator-specific optimization?

These are open engineering and research questions. Each requires a controlled experiment, not a claim by design.

## 3. Mission, vision, and objective

### Mission

Build an open, reproducible research implementation of Q-Mini-LDL, starting from a verified Q-Mini five-symbol baseline and progressing through small, testable model tiers.

### Vision

A developer should be able to clone the repository, install a documented environment, inspect the exact architecture/configuration, run unit and numerical tests, load a published checkpoint, evaluate it on documented tasks, and reproduce the published results.

### Primary objective

Establish whether Q-Mini-LDL offers a useful accuracy / model-size / memory / latency trade-off against carefully matched small baselines.

### Secondary objectives

- Publish an auditable QMA archive specification and decoder.
- Measure quantization error at tensor and group level.
- Establish correctness of the delta-memory recurrence before optimizing it.
- Measure whether latent depth improves held-out performance at a fixed compute budget.
- Deliver a CPU reference runtime and optional GPU acceleration.
- Provide clean model cards, dataset cards, examples, and a developer playground after the runtime is stable.

## 4. What success means

Success is evidence-backed and stage-specific. The project does not define success as “beating every Transformer.”

| Area | Minimum evidence of success |
|---|---|
| Baseline recovery | Exact archive decode, tensor manifest, tokenizer mapping, parameter count, and checksum verification |
| Quantization | Reproducible pack/unpack tests and equal-storage quality comparisons |
| Delta memory | Sequential reference matches the stated equations; overwrite/interference tests pass |
| Recurrent depth | Held-out benefit or a documented finding that additional loops are not beneficial |
| Training | Correct next-token targets, deterministic provenance, safe checkpoint/resume, finite loss/gradients |
| Runtime | Clean CPU install and end-to-end generation with measured RAM/latency |
| Efficiency | Measured bytes, operations, active weights, and device performance—not theoretical arithmetic alone |
| Release | Versioned weights/config/tokenizer, cards, licenses, tests, and reproducible evaluation commands |

A negative result is a valid research result when the protocol is sound and the result is reported clearly.

## 5. Target users and use cases

### Primary users

- ML researchers evaluating low-bit recurrent architectures.
- Developers studying custom quantization and compact inference formats.
- Students and independent researchers who need an inspectable CPU-first reference.
- Contributors implementing kernels, data tooling, evaluation tasks, or model-card improvements.

### Initial supported workloads

1. Next-token language modeling on a documented, appropriately licensed corpus.
2. Synthetic associative recall with key/value overwrite.
3. Parity, modulo, and finite-state tracking tasks.
4. Short and medium context retrieval with distractors.
5. Small arithmetic and structured text tasks with held-out templates.
6. Basic interactive text generation after an actual checkpoint and loader exist.

### Explicit non-goals for the first release

- Claiming general intelligence or frontier-model capability.
- Claiming guaranteed exact recall for arbitrary-length sequences.
- Claiming that latent loops are equivalent to a larger dense model.
- Claiming that all computation is multiplication-free.
- Claiming device energy savings without physical measurements.
- Shipping a demo that returns canned or synthetic output while implying it is the trained model.
- Bundling data whose redistribution rights are unknown.

## 6. Product tiers

These tiers are planning targets from the supplied report, not verified model configurations.

| Tier | Role | Intended research question |
|---|---|---|
| Nano-2M | Minimum proof of concept | Can the quantized core and delta state pass correctness and synthetic recall tests? |
| Nano-10M | Recurrent-depth study | Does selective latent iteration help under a fixed compute budget? |
| Edge-35M | Deployment-oriented candidate | Do structured recurrent memory and sparse/shared-routed FFN improve the mobile accuracy/latency frontier without self-attention? |
| Core-387M | Scaling study | Which architecture choices remain useful as width/depth increase? |
| Frontier-18B-MoE | Long-term research target | Can the design scale under distributed training and rigorous hardware accounting? |

No tier is considered available until its parameter count is generated from an executable config and its model passes the release gates.

## 7. Design principles

1. **Baseline preservation:** freeze the original Q-Mini model and decoder before making architecture changes.
2. **One change at a time:** quantization, memory transport, recurrent depth, and sparse FFN each need separate ablations; self-attention is excluded from this model track.
3. **No silent migrations:** never load a checkpoint merely because tensor shapes happen to match.
4. **CPU reference first:** the simple reference implementation defines correctness; optimized kernels must match it.
5. **Reproducible data:** every dataset has a source, license, hash, split, tokenizer, and processing record.
6. **Explicit uncertainty:** distinguish observed, derived, reported, hypothesized, and blocked facts.
7. **Open tooling:** prefer free/open-source dependencies and official upstream packages; pin versions after compatibility tests.
8. **Safe developer experience:** never execute model-generated tools or shell commands without explicit user approval and isolation.
9. **Backward compatibility:** archive format, model config, and tokenizer each have independent versions.
10. **Small pull requests:** each implementation change has tests, acceptance criteria, and measured impact.

## 8. Project boundaries and dependencies

The repository owns:
- model architecture and reference implementation;
- quantizer, packer, unpacker, and runtime;
- training and checkpoint management;
- evaluation harness and reports;
- environment manifests and CI;
- original documentation and examples.

The repository does not automatically own:
- third-party training corpora;
- upstream checkpoints;
- external tokenizer vocabularies;
- hardware-specific proprietary runtimes;
- results copied from research papers.

Each external asset must retain its own license and attribution.

## 9. Current truth

Q-Mini-LDL is attention-free. Self-attention, cross-attention, and GQA are
excluded from the model graph. Transformer models may be used as external,
separately configured comparison baselines only.

The repository now contains standard-library quantization/codec/delta references plus an experimental differentiable PyTorch attention-free model block. The raw QMA artifact, baseline source revision, verified tokenizer, complete model configuration, end-to-end trainer, checkpoint/resume manager, inference loader, and benchmark artifacts are still required.

Do not describe Q-Mini-LDL as implemented, trained, or benchmark-validated until those deliverables exist and their tests pass.
