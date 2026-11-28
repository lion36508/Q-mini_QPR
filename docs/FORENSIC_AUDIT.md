# Q-Mini baseline: forensic audit and evidence register

**Project:** Q-miu QZ1 🫆  
**Proposed architecture:** Q-Mini-LDL (Liquid-Delta-Loop Hybrid)  
**Audit type:** Source-and-claims review based on the supplied technical report and currently inspectable repository metadata  
**Status:** Partial forensic review — binary payload and raw dataset contents have not been independently decoded in this workspace

## 1. Executive finding

The supplied report describes a compact research proof-of-concept using a five-symbol weight codebook and base-5 packing. It also proposes Group-64 quantization, 2D gated delta-rule memory, adaptive recurrent depth, sparse FFNs, and optional hybrid attention.

The proposed direction is researchable, but several performance, memory, quality, and energy figures in the supplied report are not yet independently reproduced. This repository is a newly created documentation-first project: its inspected \`main\` tree initially contained only \`README.md\` and \`LICENSE\`. It did not contain the reported \`.qma\` archive, model source, tokenizer files, datasets, training code, or evaluation scripts.

The Hugging Face repository cited by the supplied report is:

- Model repository: https://huggingface.co/bikashkalita0rrr/Q-mini-v1-2m
- Its visible model card states 1,887,644 parameters, four layers, two experts, a 264-token byte-level vocabulary, and a packed model file of 579,346 bytes.
- Those are model-card/repository metadata claims, not an independent decode of the binary tensor payload.

**Audit conclusion:** retain the supplied five-symbol design as a baseline hypothesis; do not label the Q-Mini-LDL architecture implemented, trained, or benchmark-validated until the raw archive, source, exact tokenizer, data manifests, and reproducible evaluation are available.

## 2. Evidence classification

Use these labels throughout this repository:

- **Observed:** directly visible in an inspected repository/file or returned metadata.
- **Reported:** stated in the user-supplied report or upstream model card, but not independently reproduced here.
- **Derived:** calculated from explicit reported numbers or equations shown in this audit.
- **Hypothesis:** a design expectation requiring an experiment.
- **Blocked:** cannot be verified without a missing artifact, source file, or raw measurement.

| Item | Current classification | Evidence / caveat |
|---|---|---|
| New Q-mini_QPR repository is public and licensed Apache-2.0 | Observed | GitHub repository metadata and \`LICENSE\` |
| Q-mini_QPR initially contains only README and LICENSE | Observed | Recursive \`main\` tree at the inspected revision |
| Upstream HF card reports 1,887,644 parameters | Reported | Visible model card; tensor shapes not independently parsed |
| Upstream HF file is 579,346 bytes | Observed as metadata | Repository listing reports this size; binary payload not decoded |
| 123 tensors, 49 q5 tensors, 14,236 FP16 auxiliary parameters | Reported | Supplied report; archive header unavailable in this repository |
| 1,873,408 q5 parameters | Reported | Supplied report |
| 5-symbol codebook and base-5 packing | Reported | Supplied report; the archive must be decoded to prove every stored code obeys it |
| Group-64 quantization improves MSE by 2.74x | Hypothesis / reported simulation | Synthetic assumptions and script are not included |
| 2D delta memory exactly overwrites a key | Mathematically supported under stated conditions | Requires unit-normalized key and the exact update below |
| Adaptive loops improve reasoning | Hypothesis | Must be measured against fixed-depth controls |
| 10x–18x lower 128K KV cache | Blocked estimate | Layer counts, attention KV heads, head sizes, dtype, and cache accounting are not supplied |
| 4.8x–34.9x lower energy | Blocked estimate | Arithmetic energy model is not a device-level power/energy measurement |

## 3. Reported baseline model accounting

The supplied report states the following tensor-category totals:

| Category | Reported parameters | Reported fraction | Active per token (Top-1) |
|---|---:|---:|---:|
| Tied embedding/output head and final terms | 34,184 | 1.81% | 34,184 |
| CausalConvMixer | 202,240 | 10.71% | 202,240 |
| GatedDiagonalSSM | 264,192 | 14.00% | 264,192 |
| MoE router | 1,032 | 0.05% | 1,032 |
| Two routed experts across four blocks | 1,384,448 | 73.34% | 692,224 |
| Norms and residual logits | 1,548 | 0.08% | 1,548 |
| **Total** | **1,887,644** | **100.00%** | **1,195,420** |

### Arithmetic cross-check

The category totals sum to 1,887,644. The listed active counts sum to 1,195,420. Therefore:

- Reported active fraction = 1,195,420 / 1,887,644 ≈ 63.33%.
- Reported inactive expert parameters per token = 1,384,448 − 692,224 = 692,224.
- This is approximately 36.67% of all parameters.

These calculations confirm the table arithmetic only. They do not validate that the model archive contains those tensors or that runtime routing activates exactly those parameters.

## 4. Reported archive-size arithmetic

The supplied report gives these uncompressed components:

| Component | Reported bytes |
|---|---:|
| Packed q5 weight payload | 624,496 |
| FP16 auxiliary parameters | 28,472 |
| Embedded tokenizer | 6,438 |
| JSON header | 15,687 |
| Prefix | 8 |
| **Uncompressed total** | **675,101** |
| Reported compressed \`.qma\` file | **579,346** |

The uncompressed total is the exact sum of the listed components. The claimed compressed size matches the file size shown in the upstream Hugging Face repository listing.

For three base-5 symbols per byte, the ideal payload rate is 8/3 = 2.6667 bits per symbol. One FP16 scale for every 64 quantized weights adds 16/64 = 0.25 bits per weight, giving 2.9167 bits/weight before tensor padding, codebook metadata, headers, and other non-weight data.

**Important format distinction:** the supplied baseline report describes per-tensor scales for the existing archive, while the proposed LDL design introduces Group-64 scales. These are different quantization metadata layouts. Do not claim the old archive already uses Group-64 without reading its header and decoder.

## 5. Quantization claim review

The reported codebook is:

\[
\mathcal{C}=\{-1.5,-0.5,0,+0.5,+1.5\}.
\]

The report gives a scale multiplier \(c=1.4\) and decision boundaries at \(-1.0,-0.25,+0.25,+1.0\) in normalized coordinates.

The claimed +4.68 dB SQNR improvement / 2.94x lower MSE over a ternary reference is not a universal property of the five-symbol codebook. It depends on:

- the precise scale estimator and multiplier;
- the exact quantizer boundary and tie-breaking rules;
- the assumed weight distribution;
- whether the comparison uses equal effective storage bits;
- treatment of scale metadata, tensor padding, and outliers;
- whether the values are pretraining, post-training, or QAT-trained weights.

A fair comparison must use identical source tensors, explicit equal-storage accounting, and a reproducible script that reports per-tensor and per-group MSE, SQNR, clipping rate, zero rate, entropy, and final task metrics. Gaussian, Laplace, and Student-t priors are useful analytic stress tests; they do not substitute for the empirical trained-weight histogram.

The reported 51.8% zeroing of quiet channels and 2.74x Group-64 MSE improvement are synthetic scenario results until their exact generator, seeds, and implementation are committed.

## 6. Base-5 packing review

For code IDs \(c_0,c_1,c_2\in\{0,1,2,3,4\}\), the proposed byte value is:

\[
b=c_0+5c_1+25c_2,\qquad 0\le b\le124.
\]

This packs three symbols per byte and leaves byte values 125–255 unused. A decoder specification must still define:

1. symbol-to-code mapping;
2. little-endian or big-endian ordering within the triplet;
3. row/tensor boundary handling and padding;
4. final one- or two-symbol tail handling;
5. shape, dtype, scale-table, and checksum metadata;
6. rejection behavior for invalid byte values and malformed lengths.

A production loader must fail closed on an invalid code, missing scale, mismatched shape, unknown format version, or checksum failure.

## 7. Vocabulary and context review

The upstream model card reports a 264-entry byte-level vocabulary. A byte tokenizer normally needs a clearly defined mapping for all 256 byte values plus special-token IDs. The extra five IDs must be documented: for example, special tokens, control tokens, or reserved entries. If they are not defined, the tokenizer contract is incomplete.

The supplied report estimates approximately 85–95 English words in 512 byte tokens. That is corpus- and language-dependent. Report measured bytes/token and words/token on every evaluation corpus; do not use a single English estimate for multilingual behavior.

The reported convolutional receptive-field calculation is:

\[
R=1+(k-1)\sum_i d_i.
\]

For \(k=7\) and dilations \([1,2,4,8]\), \(R=1+6(15)=91\) byte positions. This arithmetic is correct under a stack of four causal convolution layers with the stated dilation schedule. It is not the same as the model's full 512-byte context: the recurrent state may carry information beyond the local convolution window, subject to its learned dynamics.

## 8. Validation-loss and memorization claim

The supplied report states \(V=264\), label-smoothing \(\epsilon=0.05\), and \(\text{best\_val\_loss}=0.4934\). It computes the minimum cross-entropy for a target distribution with probability \(1-\epsilon\) on the correct class and \(\epsilon/(V-1)\) on each other class:

\[
H_{\min}=-(1-\epsilon)\ln(1-\epsilon)
-\epsilon\ln\left(\frac{\epsilon}{V-1}\right)
\approx0.4771.
\]

The reported difference is approximately 0.0163 nats/byte (rounding may produce 0.0162). This is a useful diagnostic, but proximity to a label-smoothing floor alone does **not mathematically prove** memorization. Interpretation requires the exact loss implementation, ignored-token behavior, evaluation split construction, duplicate/leakage analysis, and an independently held-out corpus.

The supplied report also states an external-corpus validation loss of 1.2173 nats/byte. That figure is **reported, not reproduced**. Any byte-to-token or byte-to-word perplexity conversion must use the measured average bytes per token/word for the exact same corpus and tokenizer.

## 9. Gated delta-memory: conditions and caveats

The proposed per-head update is:

\[
S_t=\alpha_t S_{t-1}(I-\beta_t\hat{k}_t\hat{k}_t^\top)
+\beta_t v_t\hat{k}_t^\top.
\]

When \(\|\hat{k}_t\|_2=1\), \(\alpha_t=1\), and \(\beta_t=1\), the read along the current key is overwritten exactly: \(S_t\hat{k}_t=v_t\). An older orthogonal key is preserved when \(\alpha_t=1\); with \(\alpha_t<1\), its stored read is multiplied by the decay factor.

For a unit key, the right-transition matrix has eigenvalues \(\alpha_t\) in directions orthogonal to the key and \(\alpha_t(1-\beta_t)\) along the key. If \(0\le\alpha_t\le1\) and \(0\le\beta_t\le2\), its spectral norm is at most one. This is a one-step non-expansiveness condition for the homogeneous state transition. It does not, by itself, prove bounded state norms under arbitrary repeated writes, numerical error, non-normal implementation details, or unbounded input values. Input bounds, state diagnostics, and finite-precision tests remain required.

## 10. Claims that must remain unverified until measured

Do not publish these as achieved model results:

- universal +4.68 dB SQNR or 2.94x lower MSE;
- Group-64 improvement of 2.74x;
- exact benchmark parity or state tracking from \(\beta\in(0,2)\);
- 60%–75% FFN channel sparsity on the proposed small model;
- 10x–18x smaller KV cache at 128K;
- 4.8x–34.9x energy savings;
- 5.3x–5.5x smaller storage than every same-quality transformer;
- Nano-2M, Nano-10M, Edge-35M, or Frontier-18B quality/latency claims.

These are goals, estimates, or claims inherited from the supplied report. Each requires its own baseline, protocol, artifact, script, raw output, and hardware description.

## 11. Blocking artifacts

The following are needed to complete a true forensic audit:

- raw \`qmini_2m_packed.qma\` binary and a versioned decoder;
- exact source commit that produced the archive;
- tokenizer file and complete special-token map;
- full model config and tensor manifest;
- training logs, checkpoint metadata, optimizer state, and data split manifest;
- raw datasets or immutable source references with licenses and hashes;
- evaluation script and predictions for both reported validation sets.

Until those are present, retain the current audit status as **partial**.
