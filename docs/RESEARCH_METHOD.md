# Q-Mini-LDL — Research Method and Experiment Protocol

**Project:** Q-miu QZ1  
**Purpose:** Define how architectural claims will be tested before they are accepted  
**Status:** Protocol specification; no experiment results are implied

## 1. Research questions

| ID | Question | Null / control | Candidate |
|---|---|---|---|
| RQ-01 | Does five-symbol q5 improve quality at a constrained storage budget? | ternary and conventional 2-bit quantizers | baseline five-symbol q5 |
| RQ-02 | Does Group-64 scaling reduce error in heterogeneous matrices? | per-tensor and per-row scales | Group-32/64/128 |
| RQ-03 | Does delta-rule memory overwrite a selected association more cleanly? | additive memory and diagonal recurrent state | gated 2D delta update |
| RQ-04 | Does adaptive depth help at equal compute? | fixed 1/2/4/8/16 loops | learned halting |
| RQ-05 | Does sparse FFN improve actual inference speed? | dense FFN | event-driven gated sparse FFN |
| RQ-06 | Is hybrid GQA useful at larger tiers? | all-Delta and all-attention controls | tested mixed ratios |
| RQ-07 | Does the architecture generalize beyond a narrow repeated corpus? | baseline and matched small Transformer/SSM | LDL variants |
| RQ-08 | Can the reference run efficiently on CPU/mobile? | unoptimized CPU reference | optimized kernel/runtime |

Every question must have a written hypothesis, fixed dataset revision, compute budget, metrics, controls, and failure criterion before the experiment begins.

## 2. Baseline families

Use at least the following controls where technically comparable:

1. Original Q-Mini five-symbol baseline, once recovered and reproducible.
2. Same architecture with full-precision weights, where training permits.
3. Same architecture with the original per-tensor quantization mode.
4. Same architecture with Group-64 quantization.
5. A small dense causal Transformer matched as closely as possible in total parameters and training tokens.
6. A recurrent/SSM baseline with matched hidden-state size and token budget.
7. Ablation variants with one LDL component disabled at a time.

Do not compare models with different tokenizer, corpus, token budget, parameter count, or decoding policy and present the result as an isolated architecture improvement. If exact matching is impossible, publish the mismatch.

## 3. Quantization protocol

For each source tensor, preserve the same FP32 master values and compare quantizers on identical weights.

Record:
- total and quantized parameter counts;
- code histogram, zero rate, clipping rate;
- per-tensor and per-group MSE;
- normalized MSE and SQNR;
- scale distribution and worst-decile groups;
- actual bytes: code payload, scales, auxiliary tensors, padding, header, tokenizer, compression;
- forward-output error at representative activations;
- held-out task and language-model quality after QAT.

Run Gaussian, Laplace, and Student-t synthetic priors only as analytic stress tests. Keep their outputs separate from empirical model-weight results.

For an equal-storage comparison, account for scale overhead and metadata for every method. A five-symbol representation is not a standard fixed 2-bit code: the base-5 triplet packing rate and scale overhead must be reported.

## 4. Delta-memory protocol

### 4.1 Unit tests before language modeling

Use deterministic, hand-computable vectors/matrices:
- one key, one write, one read;
- same key rewritten with a different value;
- orthogonal key write/read;
- near-collinear keys;
- repeated identical keys;
- interleaved key/value sequences;
- decay gate sweeps;
- beta sweeps from near zero through near two.

Compare each result with an independent direct matrix calculation. Store expected outputs with dtype and tolerance.

### 4.2 Task tests

- multi-query associative recall;
- dynamic fact overwrite;
- fact retrieval after distractor bursts;
- key collision and near-collision stress tests;
- retrieval across longer sequences than seen during training;
- parity/modulo/state tracking as separate algorithmic tasks.

Report exact-match by sequence length, key count, distractor count, query position, overwrite count, and precision.

### 4.3 State stability

Log:
- maximum and mean state norm;
- update norm and write norm;
- key/query norm before and after normalization;
- alpha/beta distributions;
- NaN/Inf events;
- retrieval error versus sequence length;
- sensitivity to FP32, BF16, FP16, and quantized projections.

The spectral condition in the architecture note is a one-step homogeneous-transition bound; it is not a complete bound on all accumulated writes. Do not remove diagnostics based on that eigenvalue calculation alone.

## 5. Recurrent-depth protocol

Run fixed depth r = 1, 2, 4, 8, and 16, then learned halting. Compare at:
- equal parameters;
- equal training data/tokens;
- equal training steps or reported FLOPs;
- equal inference compute budget;
- identical tokenizer and sampler.

For every iteration, store token-level logits or compact diagnostics sufficient to measure:
- prediction stability;
- correct-to-wrong revisions;
- wrong-to-correct revisions;
- confidence calibration;
- expected and actual iteration count;
- task accuracy and loss;
- p50/p95 latency.

Do not assume that a smaller KL change means a correct answer. The stopping controller must have a hard maximum and a defined fallback.

## 6. Sparsity and MoE protocol

Compare dense, gated dense, top-k channel-sparse, shared-plus-routed, Top-1, and Top-2 variants.

Report:
- total parameters;
- active parameters per token;
- theoretical active FLOPs;
- actual kernel operations and latency;
- channel activation histogram;
- expert token count, load imbalance, gate entropy, and dropped tokens;
- quality at the same token and compute budget.

A sparse activation percentage is not a speed-up unless the implementation avoids the inactive work on the target hardware.

## 7. Hybrid attention protocol

Compare:
- all recurrent/delta;
- all attention at a matched size where feasible;
- 3:1 Delta-to-attention;
- at least one alternative ratio.

For each attention configuration, report attention-layer count, query heads, KV heads, head dimension, dtype, batch, maximum context and exact KV-cache bytes. Evaluate retrieval and language modeling separately. Keep GQA optional until the tests justify it.

## 8. Dataset and evaluation protocol

Use a train/validation/test separation at document or conversation level. Remove exact and near duplicates before any model-selection process. Keep a final external evaluation corpus untouched until final reporting.

Benchmark task families:
- byte/BPE held-out language modeling;
- MQAR and dynamic fact overwrite;
- parity, modulo and finite-state tasks;
- long-context retrieval with position sweeps and distractors;
- arithmetic/symbolic tasks with held-out templates;
- small code-generation tasks scored with tests when an isolated execution environment is available.

Every benchmark record includes dataset revision, license, split hash, tokenizer hash, prompt/template version, seed, scoring code revision, and raw predictions or aggregate outputs.

## 9. Statistical reporting

- Use multiple independent seeds for training comparisons where practical.
- Report mean and spread; use confidence intervals or bootstrap intervals where appropriate.
- Predefine the primary metric and success threshold.
- Include negative results and failed runs.
- Do not cherry-pick the best seed without reporting the distribution.
- Keep tuning and final test data separate.
- Report both normalized metrics (such as nats/byte) and tokenizer-specific metrics.

## 10. Efficiency and hardware protocol

Measure separately:
- compressed artifact size;
- uncompressed tensor bytes;
- peak process RSS;
- peak accelerator memory;
- state/cache bytes;
- prefill latency;
- decode latency per token;
- tokens/second;
- p50 and p95 latency;
- power/energy when a suitable physical measurement is available.

Record device model, CPU/GPU, instruction set, memory, OS, runtime, driver, thread count, power mode, thermal condition, warmup, repetitions, and profiler.

Arithmetic energy estimates from published hardware models must be labelled estimates. They are not device measurements.

## 11. Experiment record schema

Every experiment should be reproducible from a saved record containing:

- experiment ID and hypothesis;
- source commit and branch;
- model config hash;
- architecture/archive/tokenizer versions;
- checkpoint hash;
- dataset manifest hash and split;
- dependency lock hash;
- seed and determinism settings;
- hardware/software;
- training tokens/steps and compute budget;
- evaluation commands and generation settings;
- raw metrics and result artifact links;
- known deviations and limitations.
