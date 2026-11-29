# Cayley-Delta fast memory: reference contract

**Status:** Executable CPU/Python reference kernel; experimental architecture component  
**Package version:** 0.2.0  
**Compatibility:** Separate from the original delta-memory rule and historical QMA archive

## 1. Purpose

Cayley-Delta augments the existing gated delta-memory transition with an
orthogonal transport operator in key space. The intent is to allow a stored
association to rotate through paired key channels before the rank-one
delta write. This is a model component, not a chatbot interface and not a
claim of general intelligence or measured performance improvement.

The original delta rule remains available as a baseline. A zero rotation
generator must reproduce it numerically.

## 2. Tensor contract

For one memory head:

- state S_t in R^(d_v x d_k);
- normalized key k_t in R^(d_k), with ||k_t||_2 = 1;
- value v_t in R^(d_v);
- real skew-symmetric generator Omega_t in R^(d_k x d_k);
- scalar gates alpha_t in [0, 1] and beta_t in [0, 2].

The Cayley transport is:

    Q_t = (I - Omega_t/2) (I + Omega_t/2)^(-1)

The update is:

    S_t = alpha_t S_(t-1) Q_t (I - beta_t k_t k_t^T)
          + beta_t v_t k_t^T

The right-side operators act on the key dimension. State layout is always
[value_dim, key_dim]; transposing it changes the recurrence and is invalid.

A low-rank generator may be parameterized as Omega = U V^T - V U^T, but
this is not required by the reference API. The current implementation
accepts a dense generator and does not train it.

## 3. Mathematical properties

### 3.1 Cayley map is well-defined

Let A = Omega/2. Since A^T = -A, for any nonzero real vector x:

    x^T (I + A) x = ||x||_2^2 + x^T A x = ||x||_2^2 > 0.

Therefore I + A has no nonzero null vector and is invertible.

### 3.2 Orthogonality and orientation

    Q^T Q = I,    det(Q) = +1.

Orthogonality follows from A^T = -A and the fact that I-A and I+A
commute. The determinant is positive because the continuous path from 0
to Omega never makes I+Omega/2 singular, and Q=I at Omega=0.

The Cayley chart does not represent an orthogonal matrix with eigenvalue
exactly -1 using a finite generator. Approaching a half-turn can require
large generator values; this is a parameterization limitation to track.

### 3.3 Non-expansive homogeneous transition

Define P = I - beta k k^T. For unit k, its eigenvalue along k is
1-beta, and its eigenvalues on the orthogonal complement are 1.
Thus, for 0 <= beta <= 2:

    ||P||_2 <= 1,    ||alpha Q P||_2 <= alpha.

Consequently the homogeneous transition obeys:

    ||alpha S Q P||_F <= alpha ||S||_F.

This is a one-step bound. It is not a bound on arbitrary accumulated writes.

### 3.4 Exact overwrite at beta = 1

For unit k:

    S_t k = alpha S_(t-1) Q_t (I - beta k k^T) k + beta v_t.

At beta=1, (I-kk^T)k=0, so:

    S_t k = v_t.

The current key is written exactly, independent of the prior state and
the orthogonal transport.

### 3.5 Reflection boundary at beta = 2

At beta=2, P=I-2kk^T is a Householder reflection and is orthogonal.
When alpha=1 and the additive write is zero, the full homogeneous update
preserves the Frobenius norm:

    ||S_t||_F = ||S_(t-1)||_F.

This boundary case is useful for tests; it does not mean the normal training
configuration should always use beta=2.

### 3.6 Bound on state magnitude requires bounded writes

The full update satisfies:

    ||S_t||_F <= alpha_t ||S_(t-1)||_F + beta_t ||v_t||_2.

If alpha_t <= a < 1 and beta_t ||v_t||_2 <= b, then:

    ||S_t||_F <= a^t ||S_0||_F + b (1-a^t)/(1-a).

If decay may equal one indefinitely, this bound does not provide a uniform
state limit for arbitrary nonzero writes. Runtime gates, value magnitudes,
finite checks, and long-sequence telemetry remain necessary.

## 4. Reference implementation

Public functions:

- qz1.cayley_rotation(omega, skew_tolerance=1e-10)
- qz1.cayley_delta_update(state, key, value, omega, *, alpha, beta, ...)

The implementation uses only the Python standard library. It validates
finite inputs, matrix shapes, skew symmetry, normalized keys, and gate ranges.
Round-off-level skew asymmetry within the configured tolerance is projected
onto the nearest skew-symmetric matrix after validation. The Cayley transform
is computed with a partial-pivoted linear solve; an explicit matrix inverse is
not formed.

This is a dense correctness reference. Forming the rotation requires a dense
linear solve and is not expected to be competitive for wide key dimensions.
No GPU, mobile, low-rank, fused, or differentiable backend is included.

## 5. Validation protocol

Automated tests cover:

1. zero generator returns identity;
2. 2D Cayley rotation agrees with the analytic angle parameterization;
3. orthogonality and determinant +1;
4. a 3D block rotation leaves the unpaired axis fixed;
5. non-skew and non-square inputs are rejected;
6. zero generator matches the original delta-rule reference;
7. beta = 1 exact overwrite;
8. alpha = 1, beta = 2, zero-write Frobenius-norm preservation;
9. homogeneous Frobenius contraction bound;
10. invalid shapes, gates, non-unit keys, and input immutability.

Before optimized kernels are accepted, add property-based tests, randomized
dimension/generator sweeps, high-magnitude and near-half-turn stress cases,
independent NumPy/PyTorch parity, gradient checks, and long-sequence tests.
The reference implementation is the correctness oracle for those backends.

## 6. Cost and limitations

For key width d_k, the dense reference constructs a d_k x d_k Cayley
transform using a cubic-time linear solve, then multiplies the state by that
matrix. This is intentionally a small-dimension oracle. A production design
should investigate structured 2x2 Givens blocks or low-rank skew-symmetric
generators with a solve that exploits their structure. Such optimizations
must preserve output and gradient parity against this reference.

The component has not yet been integrated into a trainable Q-Mini-LDL model.
No accuracy, throughput, energy, or general-purpose capability claim is made.
