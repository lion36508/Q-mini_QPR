# Trainable Q-Mini-LDL PyTorch layer

**Package:** QZ1 reference 0.3.0  
**Status:** Experimental differentiable model components  
**Architecture rule:** Attention-free; no Transformer self-attention, cross-attention, or GQA

## 1. Install

The standard QZ1 reference package has no runtime dependencies. Install the
optional PyTorch extra only when using trainable layers:

    python -m pip install '.[torch]'

The CI job tests the optional path with CPU PyTorch. Use the official PyTorch
installation selector for CUDA/ROCm-specific wheels when required.

## 2. Components

### BlockCayleyDeltaMemory

Inputs:
- query, key: [batch, time, heads, key_dim]
- value: [batch, time, heads, value_dim]
- optional initial state: [batch, heads, value_dim, key_dim]

Outputs:
- memory reads: [batch, time, heads, value_dim]
- optional final state: [batch, heads, value_dim, key_dim]

Each token reads and updates its own session state in causal order. Passing
initial_state allows explicit continuation across chunks. A new request
should use a fresh state.

### QMiniLDLBlock

Input/output hidden tensor: [batch, time, model_dim].

The block performs pre-normalization, q/k/v projections, multi-head
Block-Cayley delta memory, a residual memory output projection, and a
position-wise SwiGLU residual path. There is no attention operator. All
cross-token mixing comes from the causal recurrent memory update.

## 3. Structured pairwise Cayley algorithm

For each head and adjacent key-channel pair j, the local skew generator is:

    Omega_j = [[0, omega_j], [-omega_j, 0]]

Let a = omega / 2. The closed-form Cayley transform is:

    c = (1 - a*a) / (1 + a*a)
    s = 2*a / (1 + a*a)
    Q_j = [[c, -s], [s, c]]

Then c*c + s*s = 1 and det(Q_j) = +1. If key_dim is odd, the final
unpaired channel is unchanged. The rotation is a structured block-diagonal
subset of SO(key_dim), not a full dense Cayley transform. It trades
cross-pair expressivity for O(key_dim) rotation work and O(heads*key_dim)
learned rotation/gate parameters.

## 4. Bounded gates and update

Per-head token-conditioned gates are:

    alpha = alpha_max * sigmoid(g_alpha(key)),   0 < alpha_max < 1
    beta  = 2 * sigmoid(g_beta(key)),             0 < beta < 2

The default initialization uses alpha=0.95, beta=1, and identity rotation.
Query and key vectors are safely normalized. A zero/near-zero projection
maps to a deterministic basis vector unless debug_checks=True, in which case
it raises. NaN/Inf values are not hidden by that fallback.

The recurrence is:

    transported = state @ Q
    projected = transported @ key
    state_next = alpha * (transported - beta * projected @ key.T)
                 + beta * value @ key.T
    read = state_next @ query

At beta=1, exact overwrite is preserved:
state_next @ key = value, provided key has unit norm.

## 5. Stability and state bound

For unit key and 0 <= beta <= 2:

    ||I - beta*k*k.T||_2 <= 1

The pairwise Cayley rotation is orthogonal. Therefore the homogeneous
transition is bounded by alpha <= alpha_max < 1:

    ||S_t||_F <= alpha_max*||S_(t-1)||_F + 2*||v_t||_2

If ||v_t||_2 <= V_max, then:

    ||S_t||_F <= alpha_max^t*||S_0||_F
                 + 2*V_max*(1-alpha_max^t)/(1-alpha_max)

This assumes bounded values. It does not guarantee good recall,
non-interference, reasoning accuracy, or language-model quality.

## 6. Precision and autograd

- fp16/bf16 inputs are promoted to fp32 for memory accumulation.
- Float64 remains supported for gradient checking.
- Autograd differentiates through inputs, gates, rotations, and initial state.
- Training autograd retains intermediate sequence states; backward activation
  memory grows with sequence length. This is not O(1) training memory.
- Chunked/truncated BPTT, checkpointing, and fused kernels are separate work.

## 7. Complexity and limitations

For one token, head count H, key width dk, and value width dv:
- memory update/read: O(H*dv*dk);
- pairwise state rotation: O(H*dv*dk);
- learned gate/rotation parameters: O(H*dk);
- streaming fast state: O(H*dv*dk) values.

The Python loop is a sequential correctness/training reference. No mobile,
GPU-fused, quantized-state, or low-rank cross-pair kernel is included.
See MODEL_GRAPH.md for the stacked causal model and shifted loss contract.

## 8. Test protocol

The PyTorch CI job checks shapes, odd dimensions, Delta baseline parity,
rotation orthogonality, exact overwrite, nonzero gradients, gradcheck,
512-token state-bound stress, fp16-to-fp32 accumulation, non-finite behavior,
empty sequences, debug validation, chunk continuation and future-token
isolation. These are correctness tests, not performance benchmarks.
