# Validation plan and staged roadmap

**Project:** Q-miu QZ1 🫆  
**Target architecture:** Q-Mini-LDL  
**Status:** Planned; results must be added only after execution

## 1. Release gates

No model version is called “runnable” until all gates pass.

### Gate A — Artifact integrity

- [ ] Archive format version recognized; unknown versions fail closed.
- [ ] Header, tensor manifest, offsets, lengths, and checksums validate.
- [ ] Every base-5 code is in the valid range 0–124.
- [ ] Tensor padding and tail decoding are tested.
- [ ] All tensor shapes match the config and parameter count.
- [ ] Tokenizer hash matches the model manifest.
- [ ] Missing/extra tensors are reported; silent partial loading is forbidden.

### Gate B — Mathematical correctness

- [ ] Quantizer maps boundary values deterministically.
- [ ] Group-64 scales are finite, positive, and correctly indexed.
- [ ] QAT STE forward values match the hard quantizer.
- [ ] Base-5 pack/unpack round trip is exact for all code IDs.
- [ ] Two-accumulator Add/Sub output matches a reference dot product within a stated tolerance.
- [ ] Delta-rule sequential reference satisfies exact overwrite under unit-key, \(\alpha=1,\beta=1\).
- [ ] Orthogonal-key preservation and non-orthogonal interference are tested.
- [ ] Spectral bound is checked for random normalized keys and boundary gate values.
- [ ] Chunkwise parallel output and gradients match the sequential reference.

### Gate C — Model behavior

- [ ] Causal mask: changing future tokens cannot change earlier-token logits.
- [ ] Prompt conditioning: unrelated prompts yield context-dependent outputs.
- [ ] Context-length tests at 1, 16, 64, 128, 256, 512, and the configured maximum.
- [ ] Recurrent loop count is measured rather than assumed.
- [ ] Halting false-positive and false-negative rates are recorded.
- [ ] Router expert-load and sparse-channel distributions are recorded.
- [ ] NaN/Inf, empty input, oversized input, and invalid token IDs fail safely.

### Gate D — Training and resume

- [ ] Training loss uses next-token shift (input \(x_{0:T-1}\), target \(x_{1:T}\)); it must not train the model to copy the current token.
- [ ] Train/validation/test documents are disjoint after normalization and duplicate detection.
- [ ] Dataset and tokenizer hashes are stored in checkpoints.
- [ ] Checkpoints include model, optimizer, scheduler, scaler (if used), RNG state, step, config, and provenance.
- [ ] Resume rejects incompatible config/tokenizer/dataset fingerprints.
- [ ] Fresh-data mode never silently resumes a stale dataset or checkpoint.
- [ ] An interrupted run can resume and match a non-interrupted control within documented determinism limits.

### Gate E — Runtime and release

- [ ] Clean CPU environment installs from pinned dependencies.
- [ ] CPU smoke test and complete unit suite pass.
- [ ] CPU generation produces valid text and respects stop conditions.
- [ ] Peak RAM, load time, prompt latency, decode tok/s, and p50/p95 latency are recorded.
- [ ] GPU tests (when available) compare logits against CPU reference within documented tolerance.
- [ ] Model card, dataset card, license notices, and reproducible evaluation report exist.
- [ ] Hugging Face demo starts from a clean build and loads the published model revision.

## 2. Quantization experiments

Compare the following using identical tensors and identical held-out evaluation data:

1. Existing per-tensor five-symbol baseline.
2. Group-64 five-symbol quantization.
3. Group sizes 32, 64, and 128.
4. Scale multipliers \(c\) selected from a fixed predeclared grid.
5. A ternary reference and a conventional 2-bit reference.
6. QAT and post-training quantization (PTQ), reported separately.

For every tensor and group, log:

- code histogram and zero fraction;
- clipping fraction;
- scale distribution;
- normalized reconstruction MSE;
- SQNR;
- effective bits/weight, including scale metadata and padding;
- tensor-wise outlier and quiet-channel error.

Report both aggregate metrics and worst-decile group metrics. Do not compare a five-symbol 2.67-bit representation with a 1.58-bit representation as though the storage rates were equal.

## 3. Fast-memory experiments

Required synthetic and language tests:

- single-key write/read;
- same-key overwrite;
- orthogonal-key preservation;
- near-collinear key interference;
- changing-topic decay;
- alternating facts and key collisions;
- parity and modulo counting over increasing sequence lengths;
- random permutations / finite-state tracking;
- held-out multi-key associative recall.

Compare additive memory, positive-decay diagonal state, and the proposed gated delta update with matched state size and compute. Report exact retrieval accuracy, error by sequence length, state norms, and precision sensitivity. Synthetic success is not proof of language-model quality.

## 4. Adaptive-depth experiments

Compare fixed 1, 2, 4, 8, and 16 iterations against learned halting. Use matched token budgets or report compute separately.

Track:
- next-token accuracy/loss by loop index;
- fraction of tokens changed by each extra iteration;
- correct-to-wrong and wrong-to-correct transitions;
- mean / median / p95 loop count;
- end-to-end latency;
- per-task result under a fixed compute budget.

Include a no-random-state control and a deterministic state initialization. Do not use latent KL stability as a proxy for correctness without a calibration study.

## 5. Attention-free memory and sparsity ablations

Compare the original Delta-Rule, dense Cayley reference, and trainable
pairwise block-Cayley memory at matched state size and compute. Report
rotation orthogonality, overwrite accuracy, interference, state norms,
gradient parity, and measured latency. The Q-Mini-LDL graph must not contain
self-attention, cross-attention, or GQA; Transformer systems may appear only
as external baselines.

For FFN sparsity, compare dense FFN, top-k channel gating, shared-plus-routed
MoE, and Top-1/Top-2 expert routing. Use the same data, optimizer schedule,
and active-FLOP reporting. Do not assume 60–85% sparsity is achievable at
Nano scale.

## 6. Benchmark suite

| Test family | What it measures | Required controls |
|---|---|---|
| Byte/BPE held-out language modeling | Generalization and tokenizer efficiency | Same corpus, dedup split, report nats/byte and tokens |
| MQAR / multi-key associative recall | Key-value recall and overwrite | Same sequence lengths, number of keys, and query frequency |
| Parity / Mod-3 / finite-state tracking | State tracking | Train/test lengths and state transitions separated |
| Long-context retrieval | Context scaling and precise retrieval | Position sweep, distractors, exact-match scoring |
| Multi-step arithmetic / symbolic tasks | Limited algorithmic reasoning | Held-out templates and operands |
| Small-scale coding tasks | Structured generation | Execution-based tests where sandbox is available |
| Mobile inference | Deployability | Named device, CPU threads, RAM, quantization, thermal state |

Use established task datasets only after verifying their licenses, versions, splits, and task protocols. Report baseline model sizes, parameter counts, token budgets, FLOPs, active parameters, and decode settings for every comparison.

## 7. Data governance

Every dataset source requires a manifest with:

- source URL or origin;
- version/commit/revision and retrieval date;
- license and redistribution terms;
- file name, byte size, and SHA-256;
- language and record format;
- filtering, normalization, and deduplication procedures;
- train/validation/test split method;
- personal-data review and redaction policy;
- tokenizer ID and encoding version.

Never upload a dataset as “open” until its upstream license permits redistribution. Apache-2.0 on this code repository does not override data licensing.

## 8. Benchmark report template

For each run, save a machine-readable JSON and a human-readable Markdown report with:

- model/config commit SHA;
- archive SHA-256;
- dataset fingerprint and split IDs;
- tokenizer version/hash;
- dependency lock and Python/PyTorch versions;
- seed and determinism flags;
- hardware and runtime versions;
- total and active parameters;
- training tokens, steps, wall time, and peak memory;
- validation loss, nats/byte, exact task scores, and confidence intervals;
- packed file bytes including metadata;
- load time, peak RAM, prompt latency, decode tok/s, p50/p95;
- complete command line and stdout/stderr logs.

No benchmark value should be added to README/model cards without a corresponding artifact and command to reproduce it.

## 9. Staged roadmap

### Phase 0 — Baseline artifact recovery

- Obtain the raw `.qma` file and exact source revision.
- Recover decoder, tokenizer, tensor manifest, and model configuration.
- Reproduce reported parameter/tensor counts.
- Reproduce baseline inference and the reported validation metrics.
- Freeze the baseline as an immutable version.

**Exit condition:** the archive decodes without guessing and a CPU reference can run it.

### Phase 1 — Quantization and fast-memory microbenchmarks

- Specify and test Group-64 scales and base-5 format.
- Reproduce five-symbol and ternary quantization results at equal storage.
- Implement a sequential delta-memory reference in a separate experimental branch.
- Validate overwrite, orthogonality, numerical stability, and finite-state tasks.

**Exit condition:** reference equations and tests agree; no full language-model claim yet.

### Phase 2 — Nano-2M LDL prototype

- Freeze a complete config and parameter ledger.
- Add the prelude/core/coda topology and input re-injection.
- Compare fixed and adaptive recurrent depth.
- Train from scratch or perform a documented compatible conversion; never load old weights by shape coincidence.
- Run held-out data and matched baselines.

**Exit condition:** reproducible end-to-end training and inference, with honest parameter and benchmark reports.

### Phase 3 — Nano-10M / Edge-35M experiments

- Compare structured pairwise Cayley transport against baseline Delta memory.
- Test sparse gated FFN and shared/routed MoE.
- Add MTP only after next-token baseline is stable.
- Profile CPU/mobile memory and latency.
- Publish accuracy/size/latency Pareto curves.

**Exit condition:** a measured deployment candidate and complete model card.

### Phase 4 — Public release and community testing

- Publish source, config, tokenizer, model weights, license, and cards at versioned revisions.
- Provide a CPU-friendly quick start and pinned dependencies.
- Add a Hugging Face Space only after the runtime and clean-start test pass.
- Provide reproducible sample prompts, limitations, and issue-reporting templates.

## 10. Definition of done

A phase is done only when its exit condition is met, tests are run, artifacts are committed, and evidence is linked. A plan, draft equation, or unexecuted notebook is not a completed model release.
