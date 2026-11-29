# Trainable Q-Mini-LDL PyTorch layer

**Package:** QZ1 reference 0.3.0  
**Status:** Experimental differentiable model component  
**Architecture rule:** Attention-free; no Transformer self-attention, cross-attention, or GQA

## 1. Install

The standard QZ1 reference package has no runtime dependencies. Install the
optional PyTorch extra only when using trainable layers:

    python -m pip install '.[torch]'

The tested reference environment used CPU PyTorch 2.10.0. The package metadata
declares a lower compatibility bound rather than forcing one hardware-specific
wheel. Use the official PyTorch installation selector for CUDA/ROCm/device
specific wheels, then install this repository with `--no-deps` if needed.

## 2. Components

### BlockCayleyDeltaMemory

Inputs:
- query, key: `[batch, time, heads, key_dim]`
- value: `[batch, time, heads, value_dim]`
- optional initial state: `[batch, heads, value_dim, key_dim]`

Outputs:
- memory reads: `[batch, time, heads, value_dim]`
- optional final state: `[batch, heads, value_dim, key_dim]`

The module unrolls the sequence in causal order. Each token reads and updates
its own session state; no future token is accessed. Passing `initial_state`
allows explicit state continuation across chunks. A new request should use a
fresh state.

### QMiniLDLBlock

Input/output hidden tensor: `[batch, time, model_dim]`.

The block performs:
1. pre-normalization;
2. independent query/key/value projections;
3. multi-head Block-Cayley delta memory;
4. memory output projection and residual update;
5. a position-wise SwiGLU feed-forward residual update.

There is no attention operator in this block. All cross-token mixing comes
from the causal recurrent memory update.

## 3. Structured pairwise Cayley algorithm

For each head and adjacent key-channel pair (j), the model forms a local
skew-symmetric generator:

\[
\Omega_{t,h,j} =
\begin{bmatrix}
0 & \omega_{t,h,j} \\
-\omega_{t,h,j} & 0
\end{bmatrix},
\qquad
\omega_{t,h,j}=\omega_{\max}
\tanh\!\left(
b_{h,j}+w_{h,j}^{\top}
\begin{bmatrix}
\hat k_{t,h,2j}\\
\hat k_{t,h,2j+1}
\end{bmatrix}
\right).
\]

Let (a=\omega/2). The Cayley transform is evaluated in closed form:

\[
c=\frac{1-a^2}{1+a^2},
\qquad
s=\frac{2a}{1+a^2},
\qquad
Q_{t,h,j}=
\begin{bmatrix}
c & -s\\
s & c
\end{bmatrix}.
\]

Then (c^2+s^2=1), so each block is orthogonal with determinant (+1).
If (d_k) is odd, its last unpaired channel is left unchanged.

This is a structured block-diagonal subset of SO((d_k)), not a full dense
Cayley operator. It trades cross-pair expressivity for linear-in-key-width
rotation work and (O(Hd_k)) learned rotation/gate parameters.

## 4. Bounded gates and update

Per-head token-conditioned gates are:

\[
\alpha_{t,h}=\alpha_{\max}
\sigma(w_{\alpha,h}^{\top}\hat k_{t,h}+b_{\alpha,h}),
\qquad 0<\alpha_{\max}<1,
\]

\[
\beta_{t,h}=2\sigma(w_{\beta,h}^{\top}\hat k_{t,h}+b_{\beta,h}),
\qquad 0<\beta_{t,h}<2.
\]

The default initialization uses (alpha=0.95), (eta=1), and identity
rotation. Query and key vectors are safely normalized; a zero/near-zero
projection maps to a deterministic basis vector unless `debug_checks=True`,
in which case it raises. NaN/Inf values are not hidden by that fallback.

The recurrence is:

\[
\widetilde S_t=S_{t-1}Q_t,
\qquad
p_t=\widetilde S_t\hat k_t,
\]

\[
S_t=
\alpha_t\left(
\widetilde S_t-\beta_t p_t\hat k_t^{\top}
\right)
+\beta_t v_t\hat k_t^{\top},
\qquad
y_t=S_t\hat q_t.
\]

At (eta_t=1), exact overwrite is preserved:
(S_t\hat k_t=v_t), provided (hat k_t) is unit normalized.

## 5. Stability and state bound

For unit key and (0\le\beta\le2),

\[
\left\|I-\beta kk^\top\right\|_2\le1.
\]

The pairwise Cayley rotation is orthogonal. Therefore the homogeneous memory
transition is bounded by (alpha_t\le\alpha_{\max}<1):

\[
\|S_t\|_F\le
\alpha_{\max}\|S_{t-1}\|_F+2\|v_t\|_2.
\]

If (|v_t|_2\le V_{\max}), then:

\[
\|S_t\|_F\le
\alpha_{\max}^{t}\|S_0\|_F+
\frac{2V_{\max}(1-\alpha_{\max}^{t})}
{1-\alpha_{\max}}.
\]

This bound assumes bounded values. It does not guarantee good recall,
non-interference, accurate reasoning, or good language-model quality.

## 6. Precision and autograd

- fp16/bf16 inputs are promoted to fp32 for memory accumulation.
- Float64 remains supported for gradient checking.
- The recurrence is differentiable through query, key, value, gates, rotations,
  initial state, and final state.
- Training autograd retains intermediate sequence states; backward activation
  memory grows with sequence length. This is **not** O(1) training memory.
- Chunked/truncated BPTT, checkpointing, and fused kernels are separate
  follow-up work and must match this reference numerically.

## 7. Complexity and current limitations

For one token, head count (H), key width (d_k), and value width (d_v):

- memory update/read: (O(Hd_vd_k));
- pairwise state rotation: (O(Hd_vd_k));
- learned gate/rotation parameters: (O(Hd_k));
- streaming fast state: (O(Hd_vd_k)) values.

The Python loop is a sequential correctness/training reference. No mobile,
GPU-fused, quantized-state, or low-rank cross-pair kernel is included yet.
There is no tokenizer, full language model, optimizer/trainer, checkpoint
manager, archive loader, or generated-text benchmark in this release.

## 8. Test protocol

The PyTorch CI job checks:
- standard and odd key dimensions, multi-head shapes;
- zero-rotation parity with the baseline delta rule;
- 2x2 rotation orthogonality;
- exact overwrite with non-zero learned rotation;
- finite non-zero gradients for inputs, gates, and rotation parameters;
- `torch.autograd.gradcheck`;
- 512-token bounded-state stress test;
- fp16 input / fp32 state accumulation;
- zero-vector fallback, non-finite propagation, and debug validation;
- empty sequence and invalid shapes;
- model-block forward/backward and future-token isolation.

These are correctness tests, not a quality, speed, energy, or general-purpose
capability benchmark.
