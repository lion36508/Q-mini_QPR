# Q-miu QZ1 — Release and Developer Experience Plan

**Purpose:** Define what users and developers receive at each public release  
**Status:** Planned; no runnable package or demo is claimed yet

## 1. Release philosophy

A release is a verified state of the project, not a renamed folder or a model-card upload. Every public model revision must map to:
- an exact source commit;
- one architecture config;
- one archive format version;
- one tokenizer revision;
- one checkpoint hash;
- one dataset/training provenance record;
- one evaluation report;
- a tested installation path.

## 2. Release stages

### R0 — Research blueprint

Deliverables:
- project charter, system specification and architecture decisions;
- forensic report and numerical cross-check;
- engineering backlog;
- data/license and dependency policies;
- research protocol and release plan.

Exit criteria: documentation consistency check and review of all cited claims. This stage does not imply executable model support.

### R1 — Reproducible baseline

Deliverables:
- original QMA archive and exact decoder;
- model config, tokenizer and tensor manifest;
- CPU inference entrypoint;
- baseline reproduction report;
- checksums and source revision.

Exit criteria: archive integrity, tensor counts, tokenizer round-trip and baseline outputs verified.

### R2 — Nano-2M LDL reference

Deliverables:
- quantizer, base-5 packer/unpacker and archive version;
- sequential delta-memory reference;
- prelude/core/coda reference architecture;
- fixed-depth and adaptive-depth implementations;
- numerical unit tests and tiny reproducible training loop.

Exit criteria: all mathematical tests pass, training target shift verified, checkpoint/resume works, and a small test model runs on CPU.

### R3 — Nano-10M research release

Deliverables:
- expanded config and exact parameter ledger;
- adaptive halting experiments;
- structured pairwise Cayley-vs-baseline Delta memory ablation;
- context retrieval, MQAR, parity and language evaluation.

Exit criteria: results compared against matched baselines, failure analysis included, and memory/latency measured.

### R4 — Edge-35M deployment candidate

Deliverables:
- sparse FFN and shared/routed MoE ablations;
- optimized CPU kernel where measurements justify it;
- mobile runtime profile;
- quantized model card, tokenizer, examples and checksums.

Exit criteria: actual device measurements and acceptable quality/latency/memory trade-off. The target size alone does not qualify the tier.

### R5 — Public developer playground

Deliverables:
- Hugging Face model repository with complete files;
- model card, tokenizer, config and CPU quick start;
- Gradio Space that loads the real checkpoint;
- inference controls, queue/loading state, limits and example prompts;
- linked benchmark report and known limitations.

Exit criteria: a fresh Space build loads the intended immutable model revision and completes a real prompt. A static mockup is not a model demo.

### R6 — Scale research

Deliverables:
- larger configs and parameter ledgers;
- distributed training strategy;
- scaling-law and compute-budget experiments;
- comprehensive hardware and quality comparisons.

Exit criteria: reproducible training/evaluation records. Frontier-scale plans remain aspirational until compute and data are available.

## 3. User installation journey (target)

The finished release should support this path:

1. Open the model card and read intended use, limits, license, and hardware notes.
2. Install the CPU runtime in an isolated environment.
3. Download a pinned model revision.
4. Verify the model file checksum.
5. Run archive inspection and compatibility validation.
6. Run a smoke test.
7. Start interactive chat or call the Python API.
8. Enable optional GPU backend only with matching runtime dependencies.

No step should require editing an undocumented source path manually.

## 4. Developer journey (target)

A contributor should be able to:

1. Clone repository and install the development lockfile.
2. Run formatting, lint, static checks and unit tests.
3. Inspect one module's input/output shapes and equations.
4. Run its small reference tests without downloading the full corpus.
5. Run a documented benchmark subset.
6. Add a new experiment record and raw outputs.
7. Open a PR using the project template.

The full training dataset and checkpoint must not be required to run unit tests.

## 5. Hugging Face model repository requirements

Before publishing a checkpoint, include:
- README/model card with architecture and intended use;
- config and all architecture parameters;
- tokenizer files and special-token map;
- checkpoint in the documented archive format;
- archive manifest and SHA-256;
- license and third-party notices;
- CPU installation and inference examples;
- model limitations, evaluation protocol, and raw result links;
- exact code revision and training-data manifest reference.

A custom archive requires a working loader or conversion path. Metadata tags alone do not make an arbitrary custom file runnable in the hosted inference widget.

## 6. Interactive Space requirements

The Space should:
- load actual model weights from a pinned revision;
- show model-loading and runtime errors honestly;
- expose prompt and generation settings;
- support a clear reset/new-session action;
- isolate fast state for each session;
- enforce output/context limits;
- display model version and known limitations;
- avoid logging private prompts by default;
- provide reproducible example prompts and report bugs route.

Do not launch the Space before the loader is stable and the clean-start acceptance test passes.

## 7. Release checklist

- [ ] Source tests pass on the release commit.
- [ ] Archive can be inspected and checksum verified.
- [ ] Config, tokenizer, and checkpoint hashes match.
- [ ] Model and dataset license terms are checked.
- [ ] Installation commands tested in a clean environment.
- [ ] CPU smoke test and generation example pass.
- [ ] Benchmark protocol and raw metrics are attached.
- [ ] Parameter count and model size are independently recomputed.
- [ ] Runtime RAM/latency limits are published.
- [ ] Limitations and known failures are documented.
- [ ] GitHub tag and Hugging Face revision refer to the same release.
