# Q-miu QZ1 🫆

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
- Keep Q-Mini-LDL attention-free: no Transformer self-attention or GQA is part of this model track.
- Develop a shared recurrent core; adaptive latent-depth control is currently a bounded controller prototype, not a learned Active Inference system.
- Evaluate the architecture across language, code, mathematics, time-series, audio, and algorithmic tasks; these are target domains, not demonstrated capabilities.
- Require reproducible data provenance, archive validation, CPU inference, and held-out evaluation before performance claims.

## Executable reference foundation

Current implementation milestones:
- deterministic five-symbol quantization with Group-N scaling;
- strict base-5 reference packer/unpacker;
- sequential 2D gated delta-memory reference kernel;
- dense Cayley rotation and Cayley-Delta correctness references;
- optional PyTorch BlockCayleyDeltaMemory, QMiniLDLBlock, and QMiniLDLForCausalLM;
- optional SparseBankDeltaMemory top-k event-frozen bank reference (standalone research module; not yet wired into the baseline);
- v4 THINK/CALL_ALU/EMIT controller, exact scratchpad, and beta=1 ALU-result memory injection;
- optional P=4 log-spaced multi-pole memory branch with separate recurrent states;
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
next_state = cayley_delta_update(state, key, value, beta=1.0)
~~~

## Validation and claims

A passing unit-test suite demonstrates local reference behavior only. It does
not establish task-level capability, energy efficiency, multiplier-free
execution, or superiority to a Transformer baseline. All such claims require
matched, reproducible experiments on specified hardware and datasets.
