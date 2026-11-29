# Q-Mini-LDL v5 implementation roadmap

This document tracks implementation status against the supplied v5 specification.
Experimental components remain isolated until their invariants, gradient behavior,
complexity and end-to-end utility are demonstrated.

## Architecture invariants

- The language-model core remains causal and attention-free. GQA/softmax
  self-attention is not part of the baseline architecture.
- Exact arithmetic belongs to the deterministic scratchpad/ALU, not a lossy
  distributed neural representation.
- Recurrent state is explicit and caller-owned. Memory cost must be reported
  from actual tensor shapes; it is not O(1) in model width or pole count.
- "Multiplier-free", "zero-multiplier", exact power-law memory and hardware
  speedup are not claims without matching kernels and measured hardware evidence.
- Optional research modules must not silently alter baseline checkpoints.

## Mathematical corrections

1. For log-grid quadrature of lambda^(gamma-1) d-lambda, substituting
   lambda=exp(z) gives lambda^gamma dz. Normalized weights are proportional
   to lambda_p^gamma, not lambda_p^(gamma-1).
2. For E=0.5||x-W phi(y)||^2 and epsilon=x-W phi(y), gradient descent gives
   Delta W=+eta epsilon phi(y)^T. A negative sign performs ascent.
3. Three Sinkhorn iterations yield approximate marginals. Top-k truncation
   and renormalization can change them further.
4. Phase normalization FFT(r)/(|FFT(r)|+eps) is not exactly unit magnitude.
   Superposed HRR bindings incur cross-talk and are not exact symbolic storage.
5. A finite-time Lyapunov exponent measures local dynamical sensitivity, not
   semantic truth or hallucination by itself.
6. FFT, Lorentz geometry, matrix orthogonalization and projections use
   multiplications. Zero-multiplier claims require a defined low-level kernel
   and hardware measurement.
7. Lorentz distance clamps -c<p,q>_L to at least 1, not 1+eps, preserving
   zero distance for identical points.

## Status

### Existing baseline
- Attention-free recurrent language model and explicit state continuation.
- Block-Cayley Delta memory.
- Optional finite multi-pole exponential memory (not an exact power law).
- Exact scratchpad/ALU and cognitive controller.
- Resumable training, trace dataset, tokenizer and generation path.

### v5 Phase 1
- [x] Independent Lorentz dual-space reference module: bounded tangent radius,
  stable sinh(z)/z, float32 geometry, bounded learnable curvature, Lorentz
  distance and Euclidean/hyperbolic score.
- [x] Canonical base-5 byte decoder uses exact reciprocal multiply/shift for all 125 valid byte values; exhaustive test added.
- [ ] Kurtosis-adaptive Lloyd-Max calibration and compact CSD scale encoding (current group scale remains a Python-float reference).
- [ ] Quantized linear reference path and numerical error tests.
- [ ] End-to-end integration after parity and performance tests.

The Lorentz module is not wired into language-model blocks: no hierarchy-labelled
training objective currently justifies enabling it in the baseline.

## Validation policy

Unit tests establish local invariants, not production readiness. CPU speed,
memory use, quantization error, language-model quality and training stability
require separate benchmarks.
