# Q-Mini-LDL — System Specification

**Project:** Q-miu QZ1  
**Revision:** Research specification v0.1  
**Status:** Proposed interfaces and data flow; not an implementation contract until configs and tests are committed

## 1. System overview

Q-Mini-LDL is divided into independently testable layers. Each layer has a narrow input/output contract and a reference implementation before an optimized implementation is accepted.

Conceptual data flow:

Text input → Versioned tokenizer (not yet implemented) → Token IDs → Embedding → Stacked QMiniLDLBlock recurrent fast-memory layers → Final normalization → Tied output head → Logits. The sampler/decoder are separate future runtime components.

This diagram is conceptual. The final order of delta-memory update/read, recurrent refinement, and halting must be frozen in the versioned model config and verified against a reference forward pass.

## 2. Component contracts

| Component | Input | Output | Responsibility |
|---|---|---|---|
| Tokenizer | UTF-8 text | token IDs | Stable encoding, decoding, special tokens |
| Embedding | token IDs | B x T x d | Token representation |
| Prelude | embeddings | anchor sequence e | Local causal feature extraction and input anchoring |
| Delta memory | key/value/query features and state | output and next state | Online associative update/read |
| Recurrent core | current latent state and anchor | refined latent state | Shared iterative computation |
| Halting controller | state/logits/iteration | continue or halt | Compute allocation and maximum-depth enforcement |
| Sparse FFN | normalized activations | transformed activations | Dense/sparse feed-forward ablation |
| Block-Cayley fast memory | projected query/key/value and per-session state | memory read and updated state | Attention-free causal associative memory |
| Coda | halted latent state | hidden output | Final prediction representation |
| Output head | hidden output | vocabulary logits | Next-token prediction |
| Sampler | logits and generation config | next token | Temperature/top-k/top-p/repetition policy |
| Archive loader | versioned archive | validated tensor map | Strict format, shape, checksum and dtype validation |

Each module must have documented tensor shapes, dtype behavior, state ownership, parameter count, and failure modes.

## 3. Inference lifecycle

1. Load model config, tokenizer, and archive.
2. Verify format version, config hash, tokenizer hash, archive checksum, tensor names, shapes, lengths, and scale tables.
3. Allocate the runtime state explicitly (recurrent state and delta-memory matrices).
4. Encode the prompt; reject unknown token IDs and enforce context policy.
5. Run prefill in causal order or the validated chunk-parallel implementation.
6. For each generated token, update fast memory in the documented order and evaluate the halting policy.
7. Produce logits; apply the explicit sampling and repetition-penalty policy.
8. Stop on EOS, configured stop sequence, maximum output length, or cancellation.
9. Return text and telemetry when requested: prompt tokens, generated tokens, elapsed time, loop counts, peak memory, and runtime precision.

No loader may silently skip an unknown tensor, substitute a random weight, invent a tokenizer token, or fall back to a different architecture.

## 4. Training lifecycle

1. Read an immutable dataset manifest and verify file hashes and license approvals.
2. Load the tokenizer revision identified by the model config.
3. Create a train/validation/test split at document or conversation level before chunking.
4. Deduplicate and record the normalized-document fingerprint.
5. Construct causal input/target pairs with a one-token target shift.
6. Run forward, loss, backward, gradient checks, and optimizer updates.
7. Log training/validation loss, token counts, learning rate, quantization schedule, expert load, memory norms, and halting distribution.
8. Save atomic, versioned checkpoints containing model, optimizer, scheduler, RNG, global step, dataset/tokenizer/config fingerprints, and software versions.
9. Resume only when all compatibility checks pass or the user explicitly starts a fresh run.
10. Evaluate on the untouched test split and independent external data before release.

A checkpoint from the old baseline cannot be loaded into LDL by shape matching. Any conversion requires a separately versioned migration tool and equivalence/quality tests.

## 5. Model state versus learned parameters

The system has two different classes of state:

### Slow learned parameters

Embedding weights, projection weights, normalization parameters, FFN/MoE weights, output head, and halting-controller parameters. These are trained by optimizer/backpropagation.

### Fast inference state

Per-request recurrent state, delta-memory matrices, and optional attention cache. These are initialized and updated during processing. They are not the same as optimizer-updated model weights.

Fast state must:
- be isolated per conversation/session;
- be reset on a new session by default;
- never be serialized into a shared model checkpoint unless explicitly requested and documented;
- support explicit reset and inspection;
- never leak content between users or sessions.

## 6. Attention-free architecture invariant

The model graph contains no self-attention, cross-attention, or GQA. Temporal
interactions are carried through causal local features, recurrent computation,
and per-session fast memory. Transformer models may be used as external
baselines but must not be imported as hidden fallback layers.

## 7. Mathematical subsystem contracts

### 6.1 Five-symbol quantizer

The baseline codebook is {-1.5, -0.5, 0, +0.5, +1.5}. The baseline's per-tensor quantizer and proposed Group-64 quantizer are separate modes with explicit identifiers. A model config must identify:
- codebook ID;
- scale algorithm and multiplier;
- group axis and group size;
- rounding/tie policy;
- clipping and minimum scale;
- master-weight dtype for QAT;
- scale dtype;
- archive mapping version.

### 6.2 Base-5 packer

For three code IDs c0, c1, c2 in [0,4]:

    b = c0 + 5*c1 + 25*c2

The archive contract must define digit order, tensor boundaries, padding, checksum, and invalid-byte behavior. The illustrative mapping in the architecture note must not be assumed to match an old archive until its decoder proves it.

### 6.3 Delta memory

    S_t = alpha_t S_(t-1) (I - beta_t k_hat_t k_hat_t^T)
          + beta_t v_t k_hat_t^T
    y_t = S_t q_hat_t

The implementation must state matrix orientation, head partitioning, normalization epsilon, gate parameterization, update order, precision, state initialization, and reset semantics. The optional PyTorch layer uses structured pairwise Cayley rotations and remains sequential; the original Delta-Rule and dense Cayley references remain correctness oracles. The current causal model graph stacks these blocks and applies an internal one-token target shift when labels are supplied.

### 6.4 Recurrent refinement

The core receives both previous latent state and the original prelude anchor at each iteration. The halting policy is bounded by a hard R_max; it must always terminate even if the learned gate fails. A learned gate is not allowed to remove the last valid output path.

## 8. Numerical and API errors

The runtime must raise explicit errors for:
- unsupported archive version;
- checksum mismatch;
- missing or unexpected tensor;
- tensor shape mismatch;
- invalid base-5 code byte;
- missing/non-finite quantization scale;
- tokenizer/config hash mismatch;
- invalid token ID;
- prompt longer than configured hard limit;
- non-finite logits or recurrent/delta state;
- invalid sampler configuration;
- incompatible checkpoint resume.

Error messages must identify the failing component and relevant tensor/config key without printing secrets or raw private prompt content.

## 9. Generation contract

The future public generation API should accept:
- prompt text or token IDs (never both without explicit precedence);
- maximum new tokens;
- temperature;
- top-k and/or top-p;
- repetition penalty and its window;
- stop token IDs and stop strings;
- random seed or generator;
- optional telemetry flag;
- optional cancellation callback.

The API must define deterministic behavior for temperature zero, empty prompt, EOS on first step, repeated stop strings, and overlong context. Generation settings used in benchmarks must be saved with results.

## 10. Executable causal model graph

`QMiniLDLForCausalLM` accepts integer token IDs [batch, time], runs stacked attention-free recurrent-memory blocks, and returns vocabulary logits [batch, time, vocab]. With labels, it computes cross-entropy using logits[:, :-1] against labels[:, 1:]. Fast states are explicit per-layer arguments/outputs; the model does not retain session state internally. This is a trainable forward graph, not a tokenizer or complete training/generation runtime.

## 11. Archive and compatibility versioning

Maintain three independent version values:

- archive_format_version: byte-level container format;
- model_architecture_version: tensor graph and mathematical semantics;
- tokenizer_version: vocabulary, merges, and special-token contract.

A patch to README does not change model architecture version. A change to symbol mapping, group axis, or tensor layout changes archive compatibility. A change to recurrent update order or head topology changes architecture compatibility. A tokenizer change requires its own version and cannot be treated as a metadata-only edit.
