# Q-Mini-LDL v4 runtime contract

This document describes the implemented v4 vertical slice. It separates
implemented behavior from later research targets.

## Architecture invariant

The language core remains attention-free. Token embeddings pass through
recurrent Block-Cayley Delta memory and position-wise SwiGLU blocks, then a
vocabulary projection. There is no self-attention, cross-attention, or GQA
module in this implementation.

The v4 wrapper adds controller heads to the normalized causal hidden states.
The controller predicts:
- THINK, CALL_ALU, or EMIT;
- one opcode from the closed ALU opcode set;
- source and destination register addresses;
- latent uncertainty in [0, 1];
- a non-negative residual estimate.

The controller output is a prediction only. It does not execute source text,
Python, shell commands, network calls, or arbitrary tools.

## Power-Law Multi-Pole Memory

Set `QMiniLDLV4Config.power_law_poles=4` to enable a second recurrent branch in each model block. The original Block-Cayley Delta state remains unchanged. The new state is caller-owned and has shape `[B, P, H, value_dim, key_dim]`; pass `initial_power_law_states` to continue a chunk and read `output.power_law_states` when `return_states=True`.

The rate grid is logarithmic between `lambda_min=1e-4` and `lambda_max=0.5`. For each token, a bounded controller emits `delta_t` in `[1e-4, 5]`, `gamma_t` in `[0.05, 0.95]`, and a per-head `beta_t` in `(0, 2)`. Normalized log-grid quadrature weights are proportional to `lambda_p ** gamma_t`; the common Gamma factor and grid spacing cancel after normalization. Each pole updates:

`S[t,p] = alpha[t,p] * (S[t-1,p] - beta[t] * (S[t-1,p] k[t]) k[t]^T) + beta[t] * v[t] k[t]^T`

where `alpha[t,p] = exp(-lambda_p * delta_t)` is clamped to at most `1 - 1e-6` in float32. This clamp is necessary: for the slowest pole and minimum step, the exponent magnitude is `1e-8`, and float32 can round its exponential to exactly 1. The clamp therefore perturbs the very slowest decay slightly but prevents a numerically frozen pole. Keys/queries are unit-normalized and values use `tanh` to bound the additive write.

This is a finite bank of exponential timescales, not an exact power-law kernel. The learned mixture is a finite-range approximation; its long-context quality and compute/memory costs must be measured. The extra state scales linearly with `P * H * value_dim * key_dim` per layer. No speedup or biological equivalence is claimed.

## Exact scratchpad and ALU

The standard-library ExactScratchpad defaults to 32 registers named R0-R31.
Each register stores an integer, a reduced rational Fraction, a boolean, or
an uninitialized marker. Floating-point values are rejected.

Supported operations are SET, COPY, ADD, SUB, MUL, DIV, IDIV, MOD, POW, SQRT,
EQ, LT, LE, GT, GE, AND, OR, NOT, and XOR.

Arithmetic rules:
- DIV returns an exact rational result.
- IDIV and MOD accept integer operands and use floor-division/modulo semantics,
  including negative operands.
- POW requires an integer exponent and enforces configured bit/exponent limits.
- SQRT returns only a rational exact square root. Irrational roots fail closed
  with InexactOperationError; no hidden floating-point approximation occurs.
- Boolean logic accepts bool values only; bool is not silently treated as 0/1.

Each program executes against a private register snapshot. All instructions
must succeed before the scratchpad commits the new state. A failed instruction
rolls the entire program back. A successful program increments the version
once, so an observer never sees a partially executed trace.

Resource limits bound integer/rational bit growth and program length. The ALU
is deterministic over its supported input domain; it is not a universal
symbolic algebra system and does not claim to solve arbitrary equations.

## Model-to-ALU protocol

The neural controller emits a typed ALUInstruction:
- opcode: one member of the fixed ALUOp enum;
- src1: a RegisterRef;
- src2: a RegisterRef for binary operations, otherwise omitted;
- dst: a RegisterRef.

The runtime decodes logits with confidence thresholds. Low-confidence action
or instruction predictions fail closed to THINK. CALL_ALU dispatches only the
typed instruction to ExactScratchpad. The runtime does not parse generated
text as executable code.

Operands must be written into registers by a trusted caller or an earlier
validated ALU instruction. Natural-language number extraction and automatic
trace synthesis remain outside the model; the JSONL loader accepts only
pre-tokenized, verified traces.

## Bounded latent halting

EpistemicHaltController halts after both uncertainty and residual estimates
remain below thresholds for a configurable number of consecutive steps.
An instability resets the consecutive-stability counter. A hard max_steps
limit guarantees that a latent loop cannot run indefinitely.

This is a hysteresis-based engineering controller. It is not a proof that a
model has reached a globally optimal answer. Threshold calibration and
learned uncertainty calibration require training and evaluation.

## Internal agenda

EpistemicAgenda selects caller-supplied unresolved items using a bounded,
weighted salience score over uncertainty, contradiction, and expected
information gain. It resolves ties in insertion order.

This is an auditable DMN-like task scheduler, not a full Active Inference
implementation and not a background process. A model-generated task must be
validated and explicitly enqueued before it enters the agenda.

## Nano configuration

QMiniLDLV4Config.nano_10m() defaults to a 16,384-token, 256-dimensional,
9-layer candidate with 4 memory heads, 32-dimensional keys and values, and
32 scratchpad registers. Pass the trained tokenizer's actual size as
QMiniLDLV4Config.nano_10m(vocab_size=tokenizer.vocab_size) when it differs. The instantiated parameter count is asserted in
tests rather than inferred from a marketing label. This count excludes
optimizer state, activations, recurrent memory, tokenizer tables, and runtime
buffers.

## Remaining integration work

Not yet implemented or claimed:
- trusted natural-language number/span extraction and trace synthesis;
- a bundled, licensed cognitive execution-trace corpus;
- distributed worker-sharded sampling and large-corpus streaming optimization;
- a token-level numeric round-trip verifier and supervised ALU execution traces;
- full variational Active Inference / Expected Free Energy optimization;
- sleep consolidation with shadow weights and unbiased stochastic rounding;
- 6-bit CSD scale packing and measured multiplier-free kernels;
- parallelized recurrent kernels, mobile profiling, and hardware energy tests.

## Training engine

The optional `qz1.training.QMiniLDLTrainer` provides AdamW, configurable gradient accumulation, optional CUDA fp16/bf16 autocast, constant/cosine scheduling, and atomic checkpoint writes. There is no hidden maximum-step setting: `max_steps=None` consumes the supplied iterable; callers may set an explicit per-run limit. By default the trainer requires cognitive trace targets so the controller cannot be silently left untrained.

Checkpoint compatibility is strict across model config, trainer config, parameter count, tokenizer fingerprint, and dataset fingerprint. Checkpoints include optimizer/scheduler/scaler state, Python and Torch CPU/CUDA RNG states, progress counters, and a caller-provided JSON-safe data cursor. Exact data-order resumption still depends on the caller restoring its sampler/iterator from that cursor. Checkpoints use PyTorch pickle serialization and must only be loaded from trusted local sources.

## Exact ALU-to-memory bridge

`qz1.exact_number.encode_exact_number` converts exact integers and Fractions into canonical sign/numerator/denominator decimal-digit records using pure Python. The optional `qz1.numeric.ExactNumberEncoder` turns those records into learned feature vectors with digit-position interactions and no attention. `QMiniLDLV4Runtime.inject_alu_results` routes exact ALU values to `QMiniLDLV4.inject_exact_result`, which projects them through each layer and updates every fast-memory state with a beta=1 exact-write update. In exact arithmetic the updated state satisfies `S_next @ k = v`; finite-precision execution is checked with tolerances. The original integer/Fraction remains in the scratchpad—the neural embedding is a learned representation, not an arithmetic substitute. The encoder has a configurable decimal digit limit (128 by default).

The optional `qz1.generation.QMiniLDLV4Generator` now provides greedy or top-k/top-p autoregressive generation while carrying the explicit recurrent memory state from one token to the next. When given a `QMiniLDLV4Runtime`, it decodes controller actions, executes only typed ALU instructions, injects exact results into every recurrent layer, and then samples from the updated model state. EOS handling and returned continuation states are tested. The runtime is restricted to a single batch item when an ALU scratchpad is attached; ordinary batched generation remains available without a runtime.

The optional `qz1.tokenizer.QMiniLDLTokenizer` trains byte-level BPE from a caller-provided text iterator, without loading pretrained vocabulary or weights. ByteLevel uses a 256-symbol byte alphabet. The actual trained vocabulary size must match `QMiniLDLV4Config.vocab_size`; the Nano config accepts that size as `QMiniLDLV4Config.nano_10m(vocab_size=...)`.

`qz1.data.QMiniLDLTraceDataset` indexes JSONL records and validates token alignment, action IDs, opcode arity, register bounds, and optional uncertainty/residual labels. Its collator right-pads inputs and assigns ignore labels to padding. Regression targets have explicit boolean masks; missing values and padding are excluded from regression loss. `QMiniLDLTrainer` moves these masks to the target device. No training corpus is bundled, and the project does not fabricate calculator traces from plain text.

The current code is an executable model/runtime and training foundation, not a trained autonomous agent or a verified 10M-parameter quality model.
