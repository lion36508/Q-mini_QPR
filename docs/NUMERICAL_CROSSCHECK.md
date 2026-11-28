# Numerical and mathematical cross-check of the supplied Q-Mini-LDL report

**Project:** Q-miu QZ1 🫆  
**Architecture proposal:** Q-Mini-LDL (Liquid-Delta-Loop Hybrid)  
**Purpose:** Independent arithmetic review of numerical statements in the supplied report  
**Status:** Calculations below are derived from the report's inputs; archive-level empirical claims remain unverified

## 1. Parameter accounting

The report lists the following categories:

| Category | Parameters | Recomputed share |
|---|---:|---:|
| Tied embedding/output and final terms | 34,184 | 1.8109% |
| CausalConvMixer | 202,240 | 10.7139% |
| GatedDiagonalSSM | 264,192 | 13.9959% |
| MoE router | 1,032 | 0.0547% |
| Two routed experts across four blocks | 1,384,448 | 73.3426% |
| Norms and residual logits | 1,548 | 0.0820% |
| **Total** | **1,887,644** | **100.0000%** |

The category counts sum exactly to 1,887,644.

If Top-1 activates one of two equally sized experts in every block, the report's active count is:

\[
34,184+202,240+264,192+1,032+692,224+1,548
=1,195,420.
\]

The recomputed active fraction is 63.3287%; the complementary inactive expert fraction is 36.6713%. These checks confirm table arithmetic, not the archive's actual tensor inventory or runtime routing behavior.

The report's quantized/auxiliary split also checks arithmetically:

- q5 parameters: \(1,873,408/1,887,644=99.2458\%\);
- auxiliary parameters: \(14,236/1,887,644=0.7542\%\);
- \(1,873,408+14,236=1,887,644\).

## 2. Storage accounting: three different denominators

The supplied report states 624,496 bytes for packed q5 values and 28,472 bytes for FP16 auxiliary values.

\[
\frac{624,496\cdot8}{1,873,408}
=2.6667805\text{ bits per q5 parameter}.
\]

This is consistent with three base-5 symbols per byte (ideal rate \(8/3=2.6666667\) bits/symbol), allowing a small amount of padding.

The following rate is also arithmetically correct:

\[
\frac{(624,496+28,472)\cdot8}{1,887,644}
=2.7673354\text{ bits per total parameter}.
\]

However, this 2.7673 figure includes only the packed q5 body and FP16 auxiliary values. It excludes the tokenizer, JSON header, and prefix.

Including all listed uncompressed components:

\[
624,496+28,472+6,438+15,687+8=675,101\text{ bytes},
\]

\[
\frac{675,101\cdot8}{1,887,644}
=2.8611370\text{ bits per total parameter}.
\]

Therefore the report's phrase that pairs the 675,101-byte full uncompressed footprint with 2.7673 bits/parameter mixes two different denominators. Use 2.7673 only for q5+FP16 weight body; use 2.8611 when tokenizer/header/prefix are included.

The reported compressed file size is 579,346 bytes (565.77 KiB). Relative to the listed 675,101-byte uncompressed content, this is 85.8162% of the uncompressed size, a 14.1838% reduction. The model card's file-size metadata is not a substitute for verifying the binary container and its internal declared lengths.

### Padding observation

A single flat stream of 1,873,408 q5 values would need:

\[
\left\lceil 1,873,408/3\right\rceil=624,470\text{ bytes}.
\]

The reported payload is 624,496 bytes, 26 bytes larger. Per-tensor triplet padding, alignment, or another container rule could explain this, but the cause is not established without the raw archive header and packer. Record exact per-tensor padding in the decoder manifest.

## 3. Base-5 storage budget

For three code IDs \(c_0,c_1,c_2\in\{0,1,2,3,4\}\):

\[
b=c_0+5c_1+25c_2,\qquad b\in[0,124].
\]

Thus the fixed-triplet representation uses 8/3 bits per q5 value before padding. With one FP16 scale per 64 weights, the idealized rate is:

\[
\frac{8}{3}+\frac{16}{64}=2.9166667\text{ bits/weight}.
\]

The implied FP16 storage ratio is 16/2.9166667 ≈ 5.49, but this compares only quantized weights plus the stated scales. It is not the total model-size ratio unless norms, biases, embeddings, tokenizer, metadata, alignment, and compression are included on both sides.

The report's code-to-digit ordering is not present as a verified archive specification in this repository. The mapping in the architecture document is a proposed convention until the true decoder is obtained.

## 4. Label-smoothing floor: arithmetic versus inference

For vocabulary V=264 and smoothing epsilon=0.05, the minimum cross-entropy of the stated smoothed target distribution is:

\[
H_{\min}=-(1-\epsilon)\ln(1-\epsilon)
-\epsilon\ln\left(\frac{\epsilon}{V-1}\right)
=0.477122945\text{ nats}.
\]

For a reported loss of 0.4934:

\[
0.4934-H_{\min}=0.016277055\text{ nats}.
\]

The report's 0.4771 floor and approximately 0.0162 gap are consistent to rounding. But proximity to this floor does not mathematically prove memorization. It is a warning that requires verification of the exact loss code, ignored-token handling, smoothing convention, validation split, duplicate leakage, and an independently held-out corpus.

For the separately reported external loss of 1.2173 nats/byte:

- byte perplexity: \(e^{1.2173}=3.3781\);
- a 4.2-byte/token conversion gives \(e^{1.2173\cdot4.2}=166.11\);
- a 5.2-byte/word conversion gives \(e^{1.2173\cdot5.2}=561.13\).

The latter two are only approximations. They require measured bytes/token and bytes/word on the same corpus and tokenizer; they are not universal BPE or word perplexities.

## 5. Receptive-field calculation

For four stacked causal convolutions with kernel k=7 and dilations [1,2,4,8], the stated local receptive field is:

\[
R=1+(k-1)\sum_i d_i
=1+6(1+2+4+8)=91
\]

byte positions. This arithmetic is correct under the stated stack and dilation assumptions. It describes the convolutional path, not the total sequence memory of the recurrent state.

## 6. Two-accumulator Add/Sub identity

Let A_0.5 be the sum of activations assigned to +0.5 minus those assigned to -0.5; define A_1.5 similarly for +1.5 and -1.5. Zero-valued weights contribute nothing.

Then:

\[
\sum_j x_j\hat w_j
=s_g(0.5A_{0.5}+1.5A_{1.5})
=s_g\left(0.5(A_{0.5}+A_{1.5})+A_{1.5}\right).
\]

The algebraic identity is exact over real arithmetic. Its implementation still has group-scale application, activation quantization/scaling, normalization, gating, and other operations. It only eliminates per-weight multiplication by the five-valued code within this accumulation kernel. A floating-point maximum error such as 1.04e-7 must be tied to a reproducible test, dtype, reduction order, seed, and tolerance before it is described as experimentally verified.

## 7. Gated delta-rule conditions

Use the recurrence:

\[
S_t=\alpha_tS_{t-1}(I-\beta_t\hat{k}_t\hat{k}_t^\top)
+\beta_tv_t\hat{k}_t^\top.
\]

For a unit key norm 1, alpha=1, and beta=1:

\[
S_t\hat{k}_t
=S_{t-1}(I-\hat{k}_t\hat{k}_t^\top)\hat{k}_t
+v_t\hat{k}_t^\top\hat{k}_t
=v_t.
\]

For a vector u orthogonal to the current key, the write term vanishes and the homogeneous update preserves the previous read only when alpha=1. With alpha<1, that old read is multiplied by alpha.

For a unit key, the matrix I-beta*k*k^T has eigenvalue 1-beta in the key direction and eigenvalue 1 in every orthogonal direction. The gated transition has eigenvalues alpha*(1-beta) and alpha. If alpha is in [0,1] and beta is in [0,2], its one-step operator norm is at most one.

Important limits:

- This proves a one-step non-expansive homogeneous transition, not the boundedness of the full state under arbitrary additive writes.
- When alpha=1, the transition may be non-contractive.
- A uniform bound on cumulative state needs bounded values and additional conditions on decay/write accumulation.
- The theorem on negative eigenvalues in linear RNNs motivates state-tracking experiments; it does not guarantee that this trained finite-width language model will solve parity, modulo counting, or arbitrary regular languages.

The exact-overwrite identity is a property of the stated update under exact normalization and arithmetic. The report's numerical residual 3.83e-15, and the additive-memory comparison error 5.2010, remain unverified experiment claims until the test script and inputs are supplied.

## 8. Halting expectation

For constant per-iteration halt probability lambda=0.85, a geometric stopping process has:

\[
\mathbb E[r]=1/\lambda\approx1.17647.
\]

With an eight-iteration cap and the residual probability assigned to the final iteration, the expectation remains approximately 1.17647. This supports the report's rounded 1.18-loop example under that specific constant-hazard assumption.

The reported 5.42 loops for hard tokens cannot be recomputed from the supplied text because it does not specify the per-loop lambda schedule or full exit distribution. The number should remain a reported simulation, not a verified expected value.

## 9. Unsupported or incomplete numerical claims

These values remain reported / hypothesis / blocked, not achieved Q-Mini-LDL results:

- +4.68 dB SQNR and 2.94x lower MSE versus the chosen ternary baseline;
- Gaussian/Laplace/Student-t optimal scale multipliers and zero rates;
- 51.8% quiet-channel zeroing and 2.74x Group-64 MSE improvement;
- empirical per-layer q5 histograms and all 49 actual archive scales;
- external validation loss 1.2173 unless the exact corpus and command are supplied;
- exact-overwrite residual and additive-memory comparison;
- 60–75% or 75–85% FFN activation sparsity on Q-Mini tiers;
- 10x–18x smaller 128K KV cache;
- 4.8x–34.9x arithmetic energy advantage;
- 5.3x–5.5x total model storage reduction across tiers;
- all Nano-2M, Nano-10M, Edge-35M, Core-387M, and Frontier-18B parameter, storage, and throughput projections.

## 10. Required evidence to close the audit

1. Raw qma binary, archive header, and exact decoder/source commit.
2. Per-tensor shape, dtype, q5 count, scale, offset, padding, and checksum manifest.
3. The exact tokenizer bytes and all 264 ID definitions.
4. Original analytic/simulation scripts for quantization prior claims.
5. Dataset provenance, license, content hashes, deduplication, and split manifests.
6. Evaluation command, loss implementation, and predictions for in-domain and held-out corpora.
7. Delta-memory numerical test with exact inputs, dtype, seed, and full output.
8. Hardware, software versions, operation counts, and device measurements for latency/energy claims.

Until these artifacts are available, the correct project status is theoretical specification plus partial forensic arithmetic review, not a validated model upgrade.
