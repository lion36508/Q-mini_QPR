# Environment and dependency strategy

**Project:** Q-miu QZ1  
**Goal:** clean, reproducible setup for contributors and users  
**Status:** policy and planned environment matrix; exact versions are pinned only after CI compatibility tests

## 1. Principles

1. Prefer free/open-source packages and official upstream releases.
2. Keep the reference CPU runtime install small.
3. Separate runtime, training, evaluation, and demo dependencies.
4. Do not require GPU libraries to run CPU inference.
5. Avoid installing multiple ML stacks into one environment.
6. Pin exact tested versions in lockfiles before publishing release instructions.
7. Record Python, OS, accelerator runtime, driver, and hardware in benchmark reports.
8. Reuse a maintained upstream package rather than reimplementing a large component.

## 2. Environment matrix

| Environment | Purpose | Dependency policy |
|---|---|---|
| Core CPU | Archive loading, reference model, generation | Minimal numerical/runtime dependencies only |
| Training CPU | Small tests and debugging | Core plus training framework |
| Training GPU | Full training and QAT experiments | Explicit accelerator build of training framework; separate lock |
| Evaluation | Benchmarks and metrics | Core plus only the benchmark-specific tools |
| Developer | Tests, lint, type checking, formatting | Separate dev lock |
| Hugging Face demo | Interactive web playground | Core plus Gradio; no training stack unless required |

The initial reference should prioritize CPU correctness. GPU support is an optional backend, not a prerequisite for reading the docs or validating archives.

## 3. Dependency groups

### Core runtime

Expected responsibilities:
- tensor/numerical operations;
- safe archive parsing and checksums;
- tokenizer implementation or a pinned tokenizer library;
- generation utilities.

The exact package choice must be made after baseline archive inspection. Do not add a second tensor framework unless a measured use case requires it.

### Training

Expected responsibilities:
- automatic differentiation and optimizers;
- deterministic data loading;
- checkpoint serialization;
- optional mixed precision and accelerator support.

The training framework must be version-pinned and tested independently on CPU and the target GPU/TPU environment.

### Development

Expected responsibilities:
- unit testing;
- formatting and linting;
- static type checking;
- coverage and test reporting.

Development packages must not be required by inference users.

### Demo

Expected responsibilities:
- interactive text input/output;
- generation controls;
- clear loading and runtime errors;
- optional telemetry display.

A demo dependency must not be imported by the core inference package.

## 4. Versioning and supply-chain rules

- Use exact version pins in a release lockfile.
- Record hashes where the package manager supports hashed locks.
- Avoid floating requirements such as unbounded minimum versions in release installation instructions.
- Review dependency licenses and transitive dependency changes.
- Run vulnerability scanning and update intentionally.
- Never commit local wheels, compiled caches, credentials, or user-specific machine paths.
- Prefer CPU wheels for CPU quickstart; GPU wheels belong in separate instructions.
- Do not automatically download model weights at import time.
- Model downloads must be explicit and revision-pinned.

## 5. Supported hardware policy

### CPU reference

The CPU implementation is the correctness oracle and should run on a conventional 64-bit desktop/server. Mobile CPU support is a target to measure, not an assumption.

### GPU/TPU

Accelerator-specific kernels may be added only after:
- CPU outputs and tests are stable;
- hardware requirements and installation instructions are precise;
- output/gradient parity with the reference is tested;
- fallback behavior is safe and visible.

### Mobile

Mobile constraints require separate measurements:
- peak resident memory;
- model archive bytes;
- peak activation and fast-state memory;
- prefill latency;
- single-token decode latency;
- sustained throughput and thermal behavior;
- supported instruction sets and thread count.

A small compressed checkpoint does not imply a small runtime memory footprint.

## 6. RAM and storage accounting

At minimum report:

    M_runtime = M_weights + M_scales + M_metadata
                + M_activations + M_fast_state + M_KV + M_workspace

Do not report only QMA size as required RAM. For each benchmark, measure peak process RSS and document whether the runtime keeps dequantized weights, quantized codes, or both in memory.

## 7. Install/run contract (future release)

A future release must publish commands that:
1. create an isolated environment;
2. install a named CPU or accelerator lockfile;
3. download a specific model revision;
4. verify checksum;
5. run an archive inspection command;
6. run a smoke test;
7. run a short generation example.

Do not publish placeholder commands as verified instructions. Each command must be executed in a clean CI/container environment before it is marked tested.


## Optional tokenizer dependency

The train-from-scratch byte-level BPE wrapper uses Hugging Face Tokenizers. Install it with `python -m pip install '.[tokenizers]'`. It does not download pretrained vocabularies or model weights. The actual vocabulary size returned after tokenizer training must be used in the Q-Mini-LDL model configuration.
