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
  from actual tensor shapes; it is not O(1) in model width or bank/pole count.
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
8. A fixed-size recurrent state is O(1) only with respect to sequence length.
   Its actual storage still scales with banks, heads, key/value widths and
   the number of recurrent layers.

## Status

### Existing baseline
- Attention-free recurrent language model and explicit state continuation.
- Block-Cayley Delta memory.
- Optional finite multi-pole exponential memory (not an exact power law).
- Exact scratchpad/ALU and cognitive controller.
- Resumable training, trace dataset, tokenizer and generation path.

### v5 Phase 1 — representation and geometry
- [x] Independent Lorentz dual-space reference module: bounded tangent radius,
  stable sinh(z)/z, float32 geometry for low-precision inputs and float64
  preservation for double inputs, bounded learnable curvature, Lorentz
  distance and Euclidean/hyperbolic score.
- [x] Canonical base-5 byte decoder uses exact reciprocal multiply/shift for all 125 valid byte values; exhaustive test added.
- [ ] Kurtosis-adaptive Lloyd-Max calibration and compact CSD scale encoding (current group scale remains a Python-float reference).
- [ ] Quantized linear reference path and numerical error tests.
- [ ] End-to-end integration after parity and performance tests.

### v5 Phase 2 — sparse recurrent memory
- [x] Added an isolated top-k event-frozen sparse-bank delta-memory reference:
  fixed state [B, M, H, V, K], learned top-k routing, active-bank delta
  writes, and exact no-decay/no-write preservation for inactive banks.
- [ ] Re-run the full PyTorch CI after the mixed-precision repair and sparse-bank addition.
- [ ] Add MQAR and changing-fact overwrite benchmark generators and held-out
  evaluation with matched baselines.
- [ ] Measure router load balance, bank collision/interference, selected-bank
  write error, per-step active FLOPs and real backend memory traffic.
- [ ] Add pinned-anchor/dual-clock policy, Hopfield retrieval, induction-copy
  path and nonlinear fast-weight branch only as separate ablations with tests.

The sparse-bank module is a research primitive, not the full ZAME-6 design.
Top-k routing does not guarantee balanced bank utilization or a 16x increase
in usable information capacity. It also does not yet implement pinned anchors,
Hopfield slots, induction copying, or the nonlinear micro-brain.

The Lorentz module is not wired into language-model blocks: no hierarchy-labelled
training objective currently justifies enabling it in the baseline.

## Claims that need formal correction before benchmarks

9. Under standard threshold-circuit definitions, PARITY is in TC0. Fixed
   MOD-m predicates (including MOD-3) are also represented through ACC0,
   which is contained in TC0. Therefore parity and mod-3 are useful empirical
   recurrent-state tests, but they are not witnesses that TC0 cannot compute
   these functions and cannot establish a TC0-to-NC1 separation. See
   [Hoza's circuit-complexity lecture notes](https://williamhoza.com/teaching/autumn2024-circuit-complexity/parity-vs-majority.pdf)
   and the [ECCC circuit-class definitions](https://eccc.weizmann.ac.il/report/2026/249/download/).
10. The base-5 reciprocal decoder expression (B * 205) >> 10 avoids integer
    division and modulo; it still uses integer multiplication. A shift/add
    replacement must be separately implemented and measured before claiming
    multiplier-free decoding.
11. The proposed two-accumulator identity
    0.5*A1 + 1.5*A3 = ((A1 + A3) >> 1) + A3 is exact only when the
    accumulator sum is even, or when the discarded low bit is carried into a
    correction term. For arbitrary integer accumulators, a right shift loses
    fractional information; the kernel must define and test its rounding rule.
12. Complex eigenvalues in a recurrent state do not by themselves prove that
    the architecture computes NC1 functions or escapes a circuit-complexity
    class. Any such claim needs a formal computational model and a simulation
    or lower-bound argument.
13. Lyapunov growth is a dynamical-sensitivity signal, not a calibrated
    probability of semantic error. A chaos gate needs separate calibration
    against labelled correct, incorrect, ambiguous and out-of-distribution
    answers, with precision/recall and false-positive reporting.

## Validation policy

Unit tests establish local invariants, not production readiness. CPU speed,
memory use, quantization error, language-model quality and training stability
require separate benchmarks. Benchmark results must include seeds, data
generation rules, baseline configurations, hardware, warm-up, and measurement
methodology; synthetic task accuracy must not be presented as general reasoning.
