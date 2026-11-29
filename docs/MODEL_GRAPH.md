# Q-Mini-LDL causal model graph

**Package version:** QZ1 reference 0.3.0  
**Component:** `qz1.language_model.QMiniLDLForCausalLM`  
**Status:** Executable trainable forward graph; no pretrained weights or tokenizer  
**Architecture:** Attention-free recurrent/delta model

## 1. Data flow

    input_ids [B,T]
        -> token_embedding [B,T,D]
        -> QMiniLDLBlock x num_layers
        -> final LayerNorm
        -> tied vocabulary projection
        -> logits [B,T,V]

There are no self-attention, cross-attention, or GQA operators. Cross-token
information flows through each block's causal Block-Cayley Delta memory.
The position-wise SwiGLU path does not mix information across time.

## 2. Public constructor

    QMiniLDLForCausalLM(
        vocab_size,
        model_dim,
        num_layers,
        num_heads,
        key_dim,
        value_dim,
        ffn_multiplier=2.0,
        dropout=0.0,
        alpha_max=0.999,
        alpha_init=0.95,
        omega_max=4.0,
        tie_embeddings=True,
        ignore_index=-100,
    )

All dimensions are required positive integers. Parameters are instantiated
from these arguments; use `model.parameter_count()` for the actual count.
Planning tier labels such as Nano-2M are not inferred or asserted by the API.

## 3. Forward and training contract

Input:
- `input_ids`: int32/int64 tensor [batch,time], IDs in [0,vocab_size).
- `labels` (optional): int32/int64 tensor [batch,time].
- `initial_states` (optional): one state per layer, each
  [batch,heads,value_dim,key_dim].
- `return_states`: return final per-layer states for explicit continuation.

Output is a `QMiniLDLOutput` with:
- `logits`: [batch,time,vocab_size];
- `loss`: optional scalar;
- `states`: optional tuple of per-layer fast-memory matrices.

When labels are passed, the model computes:

    logits_for_loss = logits[:, :-1, :]
    targets = labels[:, 1:]
    loss = cross_entropy(logits_for_loss, targets, ignore_index=-100)

The model performs this one-token shift internally. The final input position
has no next-token target within the current chunk. All-ignored targets yield a
finite differentiable zero loss. Labels with invalid IDs or incompatible
shapes are rejected.

This forward method does not provide an optimizer, scheduler, dataloader,
gradient accumulation, checkpoint save/resume, tokenizer, text decoder,
sampling policy, or generation loop.

## 4. Streaming and state ownership

The model never stores hidden session state in module attributes. Callers own
the returned state tuple and may pass it back as `initial_states` for the
next chunk. A new session must pass no state (or explicit zero states).
Do not share one user's fast state with another session.

A chunk-continuation test compares logits from one full sequence against the
concatenation of two chunks processed with the returned state from chunk one.

## 5. Weight tying and parameter count

The vocabulary projection shares the token-embedding parameter by default.
This removes a duplicate vocabulary matrix while keeping the normal learned
embedding/output parameter set. Set `tie_embeddings=False` for a separately
parameterized output matrix. `parameter_count()` counts instantiated
parameters and does not include optimizer state, activations, fast memory,
or quantization metadata.

## 6. Validation

The test suite covers:
- causal future-token isolation;
- logits/state dimensions and per-layer state output;
- shifted next-token loss against a manual cross-entropy calculation;
- ignored-target masking and all-ignored behavior;
- gradient flow into embedding, memory rotations, gates and FFN;
- tied embedding/output weights;
- exact chunk-state continuation;
- invalid token IDs, labels and state-count inputs;
- one-token sequence rejection when shifted loss is requested.

No language quality, reasoning, training convergence, speed, energy, or
general-purpose capability claim follows from these unit tests.
