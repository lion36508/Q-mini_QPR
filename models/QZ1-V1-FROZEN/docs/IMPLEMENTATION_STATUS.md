# Implementation status and compatibility boundary

**Release:** QZ1 reference foundation 0.3.0  
**Status:** Attention-free causal core plus executable Q-Mini-LDL v4 cognitive runtime and resumable trainer; no trained checkpoint yet.

## Implemented in this milestone

| Component | Implementation | Evidence required before production use |
|---|---|---|
| Five-symbol quantizer | Deterministic scalar threshold mapping and flattened Group-N scaling | Compare with baseline packer and source weights |
| Base-5 codec | Three code IDs per byte, canonical zero padding, explicit symbol count | Reconcile against a verified archive specification |
| Original delta memory | Sequential 2D gated delta-rule update and matrix read | Numeric parity against framework kernels |
| Cayley rotation | Dense real-skew Cayley transform computed by partial-pivoted solve | Randomized orthogonality, conditioning and half-turn stress tests |
| Cayley-Delta memory | Dense orthogonal key-space reference update | Independent framework parity, gradients, long-sequence tests |
| Block-Cayley delta memory | Trainable multi-head 2x2 Cayley rotations, content-conditioned alpha/beta gates, sequential state update | CPU PyTorch forward/backward, exact overwrite, orthogonality, gradcheck, causality and long-sequence tests |
| QMiniLDLBlock | Pre-norm memory block plus position-wise SwiGLU residual path; no self-attention | Forward/backward, state shape and future-token isolation tests |
| QMiniLDLForCausalLM | Token embedding, stacked QMiniLDLBlocks, final norm and tied output head with shifted CE loss | Logit/loss shapes, target shift, gradient flow, chunk-state continuation, causality and exact parameter count |
| Exact scratchpad ALU | 32-register default register file; exact int/Fraction arithmetic, typed booleans, bounded programs, atomic rollback | Arithmetic edge cases, rational exactness, limits, rollback and invalid instruction tests |
| Cognitive controller | THINK/CALL_ALU/EMIT, opcode/register heads, uncertainty and residual predictions | Controller shape/range tests, typed decode, fail-closed confidence tests and supervised trace-loss gradient tests |
| Cognitive supervision | Token-aligned action/opcode/register classification plus uncertainty/residual calibration losses | Ignore-mask, invalid target, joint-loss gradient and calibration-target tests |
| Bounded halting | Two-step uncertainty/residual hysteresis with a hard max-step limit | Stability reset, patience and forced-stop tests |
| Epistemic agenda | Weighted uncertainty/contradiction/information-gain ranking with stable FIFO ties | Deterministic ordering and invalid-score tests |
| QMiniLDLV4 | Causal core plus cognitive heads and joint language/control loss; Nano config with exact instantiated parameter count | Full forward, recurrent state, typed ALU dispatch and exact parameter-ledger test |
| Power-law multi-pole memory | Optional P-pole log-spaced exponential bank mixed by learned gamma; separate state and strict float32 contraction floor | Pole ordering, normalized mixture, finite edge cases, gradient flow, chunk equivalence and model/generation integration |
| Exact-number bridge | Pure-Python integer/Fraction digit records, optional learned digit encoder, per-layer beta=1 memory injection | Canonical record checks, exact-write projection invariant, gradients and state continuation |
| Autoregressive generation | Greedy/top-k/top-p sampling, EOS handling, recurrent-state continuation and optional ALU dispatch | Generation shapes, EOS, ALU dispatch and continuation tests |
| Byte-level BPE tokenizer | Optional Hugging Face Tokenizers trainer, special-token IDs, save/load and vocabulary fingerprint | Multilingual byte-level round trip, reload identity and input validation |
| JSONL trace dataset | Indexed pre-tokenized records with validated action/opcode/register labels and masked regression targets | Alignment, opcode arity, register bounds, padding masks and fingerprint tests |
| Trainer regression masks | Explicit uncertainty/residual target masks to exclude missing/padded labels | Mask validation, NaN in masked slots and gradient tests |
| Package | Installable Python package, Python 3.10+, standard-library core with optional Torch and Tokenizers extras | Build/install across supported Python versions |
| Tests | Boundary, exhaustive packing, matrix identity, Cayley invariants and invalid-input tests | Property tests, fuzzing, coverage and sustained numerical stress |

## Compatibility boundary

This code defines a **new QZ1 reference behavior** from the research specification. It does not establish compatibility with the historical .qma artifact.

This milestone does not recover or infer the historical archive header, offsets, byte order, compression, checksums, symbol mapping, tensor ordering, legacy per-tensor scales, tensor shapes, tokenizer, data, checkpoint, or inference behavior.

Do not use this package to decode or rewrite an old .qma file. A legacy decoder must be added only after its format is supported by source code, a written specification, and known-good binary fixtures.

## Quantizer contract

The scalar thresholds and tie behavior match docs/ARCHITECTURE.md. Group scales use:

    max(min_scale, scale_multiplier * mean(abs(group)))

The last partial group uses its actual number of elements. The current Python reference keeps scales as Python floats; it does not specify an on-disk FP16/FP32 representation.

## Base-5 contract

For code IDs c0, c1, and c2 in [0, 4]:

    byte = c0 + 5*c1 + 25*c2

The packer pads the final incomplete triple with zero IDs. The symbol count is mandatory at decode time. Non-zero padding, byte values above 124, truncated input and length mismatches are rejected.

## Delta-memory contract

The baseline reference update is:

    S' = alpha * S * (I - beta * k * k^T) + beta * v * k^T

Matrix shape is [value_dim, key_dim]. Keys and queries must be finite and L2-normalized. Alpha is constrained to [0, 1], beta to [0, 2]. This implementation is the sequential correctness baseline.

## Cayley-Delta contract

The experimental update is:

    Q = (I - Omega / 2) * inverse(I + Omega / 2)
    S' = alpha * S * Q * (I - beta * k * k^T) + beta * v * k^T

Omega must be real and skew-symmetric; key must be unit-normalized. The reference uses a dense partial-pivoted solve and has no third-party runtime dependency. See the [Cayley-Delta contract](CAYLEY_DELTA.md) for proofs, bounds, cost, and test coverage.

The dense Cayley implementation remains a correctness oracle. The optional PyTorch layer uses structured pairwise rotations and is differentiable, but its sequential Python loop is not yet an optimized accelerator kernel. The original Delta-Rule remains available for parity comparisons.

## PyTorch model-layer contract

Install with `python -m pip install '.[torch]'`. The optional package exposes
`qz1.torch_memory.BlockCayleyDeltaMemory`,
`qz1.model_block.QMiniLDLBlock`, and
`qz1.language_model.QMiniLDLForCausalLM`. Both are experimental. The memory module
uses per-pair 2x2 Cayley rotations, a strict decay cap `alpha_max < 1`, and
a write gate `beta = 2*sigmoid(logit)`. It accumulates fp16/bf16 inputs in
fp32. Training autograd retains sequence intermediates; this implementation
does not claim O(1) backward memory.

## Q-Mini-LDL v4 cognitive-runtime slice

The optional trainer (`qz1.training.QMiniLDLTrainer`) now provides AdamW, gradient accumulation, optional CUDA fp16/bf16 autocast, constant/cosine scheduling, explicit per-call `max_steps` and no implicit global step cap. It requires cognitive targets by default. Atomic checkpoints store model/optimizer/scheduler/scaler state, progress, Python/Torch RNG state, tokenizer and dataset fingerprints, and a JSON-safe data cursor. Loading rejects mismatched fingerprints. The caller still owns sampler restoration from the saved cursor; checkpoints use pickle and must be trusted.

The optional PyTorch package now includes `qz1.powerlaw_memory.PowerLawMultiPoleMemory`. `QMiniLDLV4Config.power_law_poles` defaults to 0 for checkpoint/backbone compatibility; set it to 4 to add four log-spaced memory poles to every block. Each layer exposes a separate `[batch, poles, heads, value_dim, key_dim]` state. The alpha cap is clamped to a representable float32 strict contraction because `exp(-1e-8)` rounds to 1.0 in float32. The resulting finite exponential mixture is only a power-law-inspired approximation.

The optional PyTorch package also includes `qz1.v4.QMiniLDLV4` and `QMiniLDLV4Config`. The model wraps the existing attention-free causal core and emits controller logits for THINK, CALL_ALU, and EMIT, plus typed opcode/register selections, a bounded uncertainty estimate, and a non-negative residual estimate. The controller has a separate supervised trace objective in `qz1.cognitive_training`; `joint_loss` combines it with causal language-model loss when targets are supplied.

The standard-library `qz1.exact_number.encode_exact_number` canonicalizes integer/Fraction inputs without floats. The optional `qz1.numeric.ExactNumberEncoder` creates digit-structured features; `QMiniLDLV4Runtime.inject_alu_results` routes exact ALU results into `QMiniLDLV4.inject_exact_result`, which performs beta=1 per-layer memory writes. The original exact value remains in the scratchpad. The standard-library `qz1.scratchpad.ExactScratchpad` provides 32 registers by default and deterministic exact integer/rational arithmetic over a closed opcode set. Programs commit atomically or roll back completely. The implementation rejects float values and non-rational square roots rather than silently rounding. `qz1.runtime.QMiniLDLV4Runtime` decodes low-confidence controller predictions as THINK and dispatches only typed ALU instructions. `EpistemicHaltController` provides two-step hysteresis and a hard maximum. `EpistemicAgenda` is a bounded, deterministic salience scheduler for explicitly enqueued internal tasks.

The Nano-10M reference configuration has a test-asserted instantiated parameter count. That count is not a claim about memory footprint, throughput, accuracy, or training completion.

## Explicitly not implemented yet

A configurable attention-free causal model, trainable tokenizer, JSONL execution-trace loader, supervised controller loss, trainer, and generation runtime are implemented. There are still no trained weights, no bundled/licensed corpus, no verified legacy archive loader, no distributed sampler, no optimized CPU/GPU kernel, no validated quality benchmark, and no Hugging Face demo. This is an executable training foundation, not a trained general-purpose foundation model.

## Validation command

From the repository root:

    python -m compileall -q src tests
    python -m pip install --no-deps .
    python -m unittest discover -s tests -v

The GitHub Actions matrix executes core checks on Python 3.10–3.13. Separate CPU jobs install optional Tokenizers and PyTorch extras and execute their test suites.
