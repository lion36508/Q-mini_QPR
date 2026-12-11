# Q-Mini-LDL: mathematical architecture specification

**Project:** Q-miu QZ1 🫆  
**Architecture name:** Q-Mini-LDL (Liquid-Delta-Loop Hybrid)  
**Document status:** Design specification with reference kernels and an experimental trainable PyTorch block  
**Baseline:** Reported Q-Mini five-symbol Add/Sub model

## 1. Design intent

Q-Mini-LDL is a proposed hybrid of:

1. Group-64 five-symbol weight quantization and base-5 storage;
2. a two-dimensional gated delta-rule fast-weight memory;
3. a shared recurrent core with selective latent-depth iterations;
4. sparse gated feed-forward computation;
5. tied output embeddings and optional multi-token prediction.

Q-Mini-LDL is intentionally attention-free: self-attention/GQA is not part of this model architecture. External attention models may be used only as comparison baselines.

The design separates **slow learned parameters** from **fast test-time memory state**. The fast state is constant with respect to sequence length for fixed model width and head count, but it is not a scalar or free: a head state contains d_v × d_k values and consumes memory proportional to the matrix dimensions. The slow weights store general statistical structure. The fast matrix state stores context-specific key/value associations. Recurrent depth allocates extra compute only where evaluation shows it is useful.

This is a research hypothesis, not a claim that the resulting system will outperform Transformers or existing SSMs.

## 2. Notation and tensor conventions

- \(B\): batch size.
- \(T\): sequence length.
- \(d\): model width.
- \(d_k,d_v\): key and value dimensions per memory head.
- \(H\): number of fast-memory heads.
- \(G=64\): quantization group size.
- \(V\): tokenizer vocabulary size.
- \(R_{\max}\): maximum recurrent refinement iterations.
- \(W\): full-precision master weights during QAT.
- \(\hat W\): dequantized quantized weights used by the forward computation.
- \(S_t^{(h)}\in\mathbb{R}^{d_v\times d_k}\): fast-memory matrix for head \(h\).

All matrix multiplication shapes and head layouts must be recorded in a machine-readable config before implementation.

## 3. Group-64 five-symbol quantization

### 3.1 Codebook and scaling

The five-symbol codebook is:

\[
\mathcal C=\{-1.5,-0.5,0,+0.5,+1.5\}.
\]

For each output row and each consecutive group \(g\) of \(G=64\) input weights, define:

\[
s_g=\max\left(s_{\min},c\cdot\frac{1}{G}
\sum_{j=1}^{G}|w_{g,j}|\right),
\qquad
u_{g,j}=\frac{w_{g,j}}{s_g}.
\]

The supplied baseline uses \(c=1.4\). In LDL, \(c\) is a configurable research hyperparameter and must be selected by empirical QAT and equal-storage comparison; it must not be assumed universally optimal.

A nearest-level quantizer with the supplied normalized decision boundaries is:

\[
q(u)=
\begin{cases}
-1.5,&u<-1.0\\
-0.5,&-1.0\le u<-0.25\\
0,&-0.25\le u\le0.25\\
+0.5,&0.25<u\le1.0\\
+1.5,&u>1.0.
\end{cases}
\]

The exact equality/tie convention at \(-1.0,-0.25,0.25,1.0\) must be fixed in the format specification and tested. The quantized reconstruction is:

\[
\hat w_{g,j}=s_g\,q(u_{g,j}).
\]

For numerical robustness, \(s_{\min}\), NaN/Inf rejection, and maximum permitted scale values must be explicit in config and decoder validation.

### 3.2 Liquid soft-to-hard QAT

Let the ordered codebook entries be \(c_m\in\mathcal C\). One possible differentiable relaxation is:

\[
p_m(u;\tau)=
\frac{\exp(-(u-c_m)^2/\tau)}
{\sum_n\exp(-(u-c_n)^2/\tau)},
\qquad
q_{\mathrm{soft}}(u)=\sum_m p_m(u;\tau)c_m.
\]

Then use a straight-through forward value:

\[
q_{\mathrm{STE}}=
q_{\mathrm{soft}}+
\operatorname{sg}\left(q_{\mathrm{hard}}-q_{\mathrm{soft}}\right),
\]

where \(\operatorname{sg}\) is stop-gradient. Temperature \(\tau\), schedule, clipping, and tie behavior are experiment parameters; this relaxation is a proposed explicit choice, not a claim about the old archive's training code.

A candidate hardness schedule is:

\[
a(t)=a_0+(1-a_0)\frac{1-\cos\left(\pi
\min(1,t/(\rho T_{\mathrm{total}}))\right)}{2},
\]

with \(a_0=0.20\) and \(\rho=0.75\). This reaches full hardness at 75% of training and holds it for the last 25%. The report's \(a(t)\) notation should not be confused with the memory decay gate \(\alpha_t\).

Training retains master weights in a sufficiently precise format. The inference archive stores discrete code IDs plus all scales and metadata. Tests must compare the QAT forward result with the decoder's reconstruction.

### 3.3 Two-accumulator Add/Sub reduction

For one 64-weight group and activation vector \(x\), define signed accumulators:

\[
A_{0.5}=
\sum_{j:q_j=+0.5}x_j-
\sum_{j:q_j=-0.5}x_j,
\]

\[
A_{1.5}=
\sum_{j:q_j=+1.5}x_j-
\sum_{j:q_j=-1.5}x_j.
\]

The group dot product is:

\[
\sum_j x_j\hat w_j
=s_g\left(0.5A_{0.5}+1.5A_{1.5}\right)
=s_g\left(0.5(A_{0.5}+A_{1.5})+A_{1.5}\right).
\]

This replaces multiplication by the five-valued weight code with sign-controlled accumulation and half-scaling. It does **not** remove every multiplication from the complete model: activation scaling, group scale application, projections outside this kernel, normalization, gates, softmax, and other operations may still multiply. The phrase “multiplication-free” must be scoped to the inner codebook-weight accumulation only, unless a target-specific kernel proves more.

Any claim of fewer instructions or lower energy requires a real kernel and profiler on a named CPU/GPU. Floating-point reduction order may introduce rounding differences; fixed-point/INT8 implementations need overflow and saturation proofs.

## 4. Base-5 packing and archive format

One possible code-ID mapping (not yet verified against the baseline archive) is:

| Symbol | Code ID |
|---:|---:|
| -1.5 | 0 |
| -0.5 | 1 |
| 0 | 2 |
| +0.5 | 3 |
| +1.5 | 4 |

For three IDs \(c_0,c_1,c_2\):

\[
b=c_0+5c_1+25c_2,\qquad 0\le b\le124.
\]

The nominal weight payload is three symbols per byte, or \(8/3\) bits per symbol. With one FP16 scale per 64 weights, the idealized weight-plus-scale rate is:

\[
\frac{8}{3}+\frac{16}{64}=2.916\overline{6}
\quad\text{bits/weight}.
\]

This rate excludes row/tensor padding, headers, tokenizer, biases, norms, alignment, checksums, and compression. Published model size must include all of them.

The new Group-64 archive requires an explicit version identifier and a schema containing: tensor name, shape, logical dtype, quantization codebook ID, group size, group ordering, scale dtype, scale offset/length, packed-data offset/length, padding count, tokenizer hash, model-config hash, and checksum. Old per-tensor-scale archives must use a separate decoder path; no format guessing or fallback is allowed.

## 5. 2D gated delta-rule fast memory

### 5.1 Projections and normalization

For each head, derive local features using a causal short convolution (candidate kernel size \(k=4\)) and learned projections:

\[
q_t=W_q z_t,\quad
k_t=W_k z_t,\quad
v_t=W_v z_t.
\]

Normalize keys and queries with a defined epsilon:

\[
\hat k_t=\frac{k_t}{\max(\|k_t\|_2,\epsilon)},\qquad
\hat q_t=\frac{q_t}{\max(\|q_t\|_2,\epsilon)}.
\]

The exact placement of convolution, normalization, and gates is a design choice to be ablated. Do not claim it is identical to a published implementation.

### 5.2 State update and retrieval

Use a head-specific matrix \(S_t\in\mathbb{R}^{d_v\times d_k}\):

\[
S_t=\alpha_t S_{t-1}
(I-\beta_t\hat k_t\hat k_t^\top)
+\beta_t v_t\hat k_t^\top,
\]

\[
y_t=S_t\hat q_t.
\]

Here \(\alpha_t\in[0,1]\) controls global decay and \(\beta_t\in[0,2]\) controls directional overwrite strength. The report proposes the open interval \((0,2)\); endpoints are useful for limit analysis and may be excluded in the runtime config.

For a unit key and \(\alpha_t=1,\beta_t=1\):

\[
S_t\hat k_t=v_t.
\]

An older key orthogonal to \(\hat k_t\) is unchanged when \(\alpha_t=1\). With \(\alpha_t<1\), orthogonal stored reads decay by \(\alpha_t\). Similar/non-orthogonal keys interfere and must be evaluated.

### 5.3 Spectral condition

For \(\|\hat k_t\|_2=1\), the homogeneous right-transition matrix

\[
A_t=\alpha_t(I-\beta_t\hat k_t\hat k_t^\top)
\]

has eigenvalue \(\alpha_t\) in directions orthogonal to \(\hat k_t\), and \(\alpha_t(1-\beta_t)\) in the key direction. Under \(0\le\alpha_t\le1\) and \(0\le\beta_t\le2\), the one-step operator norm is at most one.

This is a useful non-expansive bound for the homogeneous one-step transition. It does not imply strict contraction when alpha_t = 1, nor does it bound the accumulated additive write term for arbitrary input sequences. A bound on state magnitude also needs bounded values and either a uniform decay condition or a separate bound on cumulative writes. Required safeguards include bounded projections, finite-value checks, state-norm telemetry, precision tests, and long-sequence stress tests.

### 5.4 Chunkwise training

A chunkwise WY/UT parallel algorithm may be investigated for training. Its implementation must be derived from the exact recurrence above, and outputs/gradients must be compared against a simple sequential reference at small sizes. The sequential reference is the correctness oracle; parallel speed is secondary until numerical equivalence is established.

## 6. Prelude–recurrent core–coda depth

Let token embeddings be \(x_{1:T}\). The prelude computes anchors:

\[
e=\mathcal P_{\theta_P}(x_{1:T}).
\]

The shared core is recurrent:

\[
s^{(i)}=\mathcal R_{\theta_R}(s^{(i-1)},e;S),
\qquad i=1,\ldots,R_{\max}.
\]

The coda produces next-token logits:

\[
\ell=\mathcal C_{\theta_C}(s^{(r)}).
\]

Input anchors must be re-injected on every recurrent pass; otherwise recurrence can drift away from the original input. The exact injection operator and normalization are implementation choices.

The supplied report proposes a truncated-normal random \(s^{(0)}\) with variance 0.4. This is **not** a default requirement: random recurrent initialization can add path variance and harm reproducibility. Compare zero state, learned state, and bounded random state under matched seeds and FLOPs before selecting one.

## 7. Adaptive halting

For token \(t\) at loop \(i\), a halting network emits \(\lambda_{t,i}\in(0,1)\). Define:

\[
p_{t,i}=\lambda_{t,i}\prod_{j<i}(1-\lambda_{t,j})
\quad (i<R_{\max}),
\]

and assign remaining probability mass to the last loop:

\[
p_{t,R_{\max}}=\prod_{j<R_{\max}}(1-\lambda_{t,j}).
\]

Then:

\[
\mathbb E[r_t]=\sum_{i=1}^{R_{\max}} i\,p_{t,i}.
\]

A training loss may add a ponder-cost term to next-token loss. The coefficient and prior must be selected by validation, not copied as a universal constant.

At inference, stopping can also monitor distribution change, for example:

\[
D_{\mathrm{KL}}(p_t^{(i)}\|p_t^{(i-1)})<\delta.
\]

A small KL change alone is not proof that a prediction is correct. Evaluate overthinking, false halts, missed hard tokens, and latency distributions. Report mean, median, and p95 loops per generated token.

## 8. Sparse gated FFN and MoE

A small Nano tier should first compare a dense gated FFN with an event-driven top-k gated FFN. A larger tier may compare a shared expert plus routed experts. The model must expose per-expert token counts, dropped-token counts, gate entropy, active channels, and load distribution.

Do not assume high sparsity transfers from billion-parameter pretrained models to a 2M–35M model. The cited SGA-Sparse work reports results on 1B–8B models after approximately 30B training tokens; this is motivation for an experiment, not a performance prediction for Q-Mini-LDL.

The baseline report states Top-1 routing leaves half the two-expert parameter group inactive per token. The new design should compare:
- dense FFN;
- shared dense FFN plus routed MoE;
- Top-1 and Top-2 routing;
- native-gate top-k channel sparsity.

Use identical token budgets and active-FLOP accounting.

## 9. Attention-free architecture invariant

The Q-Mini-LDL model graph does not contain self-attention, cross-attention,
or GQA blocks. Cross-token information flow is provided by causal recurrent
updates and fast memory. Dense Transformer models may appear in evaluation
tables only as external baselines; their operators must not be imported into
the Q-Mini-LDL implementation.

Every model-block test must verify that changing a future token cannot change
earlier outputs. This invariant is part of the architecture contract, not a
temporary Nano-tier restriction.

## 10. Multi-token prediction

For optional future-token heads \(k=1,\ldots,D\), use a separately weighted causal loss:

\[
\mathcal L_{\mathrm{MTP}}=
\sum_{k=1}^{D}\lambda_k
\operatorname{CE}(\ell^{(k)}_t,x_{t+k}).
\]

MTP is first a training objective. Speculative decoding requires a separate verified acceptance/rejection protocol and must not be claimed merely because an auxiliary head exists.

## 11. Total objective (candidate)

A candidate objective is:

\[
\mathcal L =
\mathcal L_{\mathrm{next}}
+\lambda_{\mathrm{aux}}\mathcal L_{\mathrm{router}}
+\lambda_{\mathrm{ponder}}\mathcal L_{\mathrm{ponder}}
+\lambda_{\mathrm{mtp}}\mathcal L_{\mathrm{MTP}}
+\lambda_{\mathrm{reg}}\mathcal L_{\mathrm{quant}}.
\]

Every coefficient must be explicit in config and reported. If an auxiliary loss is removed, routing balance still requires diagnostics and a defined policy. “Loss-free” balancing is not equivalent to “no need to inspect expert load.”

## 12. Scale tiers: targets, not achieved specifications

The supplied report proposes these broad tiers:

| Tier | Proposed role | Main experiment |
|---|---|---|
| Nano-2M | Pure recurrent/delta core, no attention | Quantization, overwrite, parity, context baselines |
| Nano-10M | Wider attention-free recurrent core and adaptive loops | Long-context retrieval and loop ablations |
| Edge-35M | Sparse FFN/shared+routed experts and MTP | Mobile runtime and accuracy/latency Pareto without self-attention |
| Core-387M | Wider hybrid model | Longer reasoning/retrieval evaluations |
| Frontier-18B-MoE | Large-scale research target | Distributed training and full hardware study |

Parameter counts, layer splits, storage estimates, context lengths, and energy figures from the supplied report remain unverified targets. Recompute all parameters from an executable config and explicit tensor-shape table before choosing a tier. Recompute storage from the exact archive format, including all scales and metadata.

## 13. Non-goals and explicit limits

- No claim that recurrent depth automatically equals improved reasoning.
- No claim that a fixed-size fast state guarantees exact arbitrary-length verbatim recall.
- No claim that five-symbol quantization is better at equal quality or equal bit budget until measured.
- No claim that Add/Sub accumulation eliminates all multiplications in the model.
- No self-attention/GQA operators in the Q-Mini-LDL model graph.
- No claim of measured device energy without physical measurement.
- No claim of parity/modular counting from a spectral condition alone; test the actual finite-precision network.
- No migration of old weights into new shapes without a documented conversion and equivalence test.


## 14. Cayley-Delta transport extension

The experimental memory variant composes an orthogonal key-space transport
with the gated delta update:

    Omega_t^T = -Omega_t
    Q_t = (I - Omega_t/2) (I + Omega_t/2)^(-1)
    S_t = alpha_t * S_(t-1) * Q_t * (I - beta_t * k_t * k_t^T)
          + beta_t * v_t * k_t^T

For a real skew-symmetric generator, Q_t is in SO(d_k). For unit k_t and
beta_t in [0, 2], the homogeneous right transition has operator norm at most
alpha_t. At beta_t=1, exact overwrite is preserved. At alpha_t=1 and
beta_t=2 with zero additive write, the Frobenius norm is preserved.

The dense reference implementation and detailed proof contract live in
[CAYLEY_DELTA.md](CAYLEY_DELTA.md). It is not yet a trainable layer and its
dense linear solve is not an optimized runtime. The original Delta-Rule
remains the baseline for controlled comparisons.


## 15. Trainable attention-free PyTorch reference block

The optional PyTorch extra adds two executable components:

- `BlockCayleyDeltaMemory`: multi-head differentiable fast memory with
  content-conditioned pairwise 2x2 Cayley rotations and bounded gates;
- `QMiniLDLBlock`: pre-normalized query/key/value projections, recurrent
  memory, an output projection, and a position-wise SwiGLU residual path.

For adjacent key channels, define a local skew block

    Omega_j = [[0, omega_j], [-omega_j, 0]]

and its Cayley rotation

    a_j = omega_j / 2
    c_j = (1 - a_j^2) / (1 + a_j^2)
    s_j = 2*a_j / (1 + a_j^2)
    Q_j = [[c_j, -s_j], [s_j, c_j]]

Each block is in SO(2), so the block-diagonal transport is orthogonal. If
key_dim is odd, the final unpaired channel is left unchanged.

The learned local generator is conditioned on the corresponding normalized
key pair. Per-head gates use alpha = alpha_max * sigmoid(g_alpha(k)) with
alpha_max < 1 and beta = 2 * sigmoid(g_beta(k)). The state update preserves
exact overwrite at beta=1.

This is a structured pairwise subset of SO(d_k), not a full dense Cayley
operator. It trades cross-pair expressivity for linear-in-key-width rotation
work and O(H*d_k) learned rotation/gate parameters. The dense reference and
the pairwise trainable form must be compared experimentally.

See [TORCH_MODEL_LAYER.md](TORCH_MODEL_LAYER.md) for tensor contracts,
complexity, proof conditions, training-memory caveats, and examples.


## 16. Executable attention-free causal model graph

The optional PyTorch module `QMiniLDLForCausalLM` now composes a complete
small causal forward graph:

1. token embedding;
2. a configurable stack of `QMiniLDLBlock` recurrent-memory blocks;
3. final normalization;
4. a vocabulary projection, tied to the embedding matrix by default.

Input token IDs have shape [batch, time]. Logits have shape
[batch, time, vocabulary]. There are no positional embeddings in this
initial graph; sequence order enters through the causal state transition.
There is no self-attention, cross-attention, or GQA operator.

When labels are provided, the model applies the causal shift internally:

    loss = CE(logits[:, 0:T-1], labels[:, 1:T])

Labels equal to -100 are ignored. An all-ignored shifted target returns a
finite differentiable zero loss. Each layer's fast memory state is explicit
caller-owned state; passing the returned states with a later chunk continues
the same stream. New sessions must start from fresh state.

This provides an executable training forward graph, not a tokenizer,
dataset, optimizer loop, checkpoint manager, generation sampler, pretrained
weights, or trained model release. See [MODEL_GRAPH.md](MODEL_GRAPH.md).
