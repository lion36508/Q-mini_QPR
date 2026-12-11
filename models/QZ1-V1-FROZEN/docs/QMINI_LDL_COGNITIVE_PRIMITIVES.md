# Q-Mini-LDL Cognitive Primitives — Phase 1

This document records the first isolated implementation group for the eight-part
cognitive specification. These modules are optional PyTorch reference
components. They are not enabled in the default language-model graph.

## Implemented in this phase

### 1. Two-compartment dendritic operator

`TwoCompartmentPyramidalDendrite` maintains separate basal and apical
projections, uses a sigmoid coincidence/calcium gate, ReLU-squared activity,
and top-k forward sparsification with a straight-through gradient. The
per-token hidden activity has at most `top_k` selected channels.

This is a dense floating-point PyTorch reference. It is not yet a 5-Symbol
shift/add kernel and does not establish multiplier-free execution.

### 2. DA/ACh/NE-style gain system

`TriNeuromodulatoryGainSystem` computes:
- ACh as a learned sigmoid of the current context;
- NE from fast/slow prediction-error EMAs and an error-variance estimate;
- DA from the decrease/increase in epistemic uncertainty.

Working-memory decay is reduced by NE. Pinned channels ignore the NE reset,
but their decay is still capped at `1 - contraction_margin`; an exact
`alpha=1` anchor would break strict contraction. Beta is clamped to
`[0, 2 - beta_margin]`.

The bound
`alpha_eff * max(1, abs(1 - beta_eff)) < 1`
is valid for a unit-key rank-one delta projector and orthogonal transport.
It is not a blanket guarantee for arbitrary learned recurrence matrices.

### 6. ACC conflict and listener-belief tracking

`ACCConflictMonitor` combines first-pass/current-state cosine disagreement
with the top-two action-logit margin. `allow_early_halt` requires residual,
chaos, ACC and optional contradiction guards to pass simultaneously.

`SecondOrderUserBeliefTracker` changes listener-state only when the explicit
external-input mask is true. Silent latent loops preserve the state exactly.
The tracker is a compact learned belief representation, not a claim that the
model knows a real person's private mental state.

### 8. Unified cognitive energy and stability primitives

`UnifiedCognitiveEnergy` combines non-negative epistemic, sheaf, bridge, ACC,
and positive-Lyapunov terms. `UnifiedExecutivePolicy` emits THINK, CALL_ALU,
and EMIT probabilities.

`BirkhoffResidualMixer` uses a convex combination of fixed permutation
matrices. Its output is exactly doubly stochastic up to floating-point
round-off, so its operator 2-norm is one. This is a restricted family inside
the Birkhoff polytope, not a general learnable parameterization of every
doubly-stochastic matrix.

`delta_contraction_report` checks the rank-one delta bound. The
Port-Hamiltonian helper verifies symmetric positive-semidefinite dissipation
and checks `dH/dt <= supply_rate`.

## Corrections to supplied equations

1. Pinned decay values must remain strictly below one if strict contraction is
   claimed. "Pinned" means very slow, not mathematically non-decaying.
2. The delta contraction result assumes a unit-norm key and orthogonal
   transport. A generic trainable state matrix does not inherit this bound.
3. A finite-step Sinkhorn projection is generally approximately doubly
   stochastic; it cannot be used as an exact spectral-norm proof. The current
   mixer uses a convex permutation mixture instead.
4. ACC conflict measures disagreement and output ambiguity, not the truth or
   falsity of an answer. It must be calibrated on labelled data.
5. A positive Lyapunov exponent is a local-sensitivity statistic, not by
   itself a calibrated hallucination probability.
6. The existing 32-register deterministic ALU remains the arithmetic
   authority. These neural modules only select or verify cognitive actions.

## Deferred ablations

The next phase keeps the remaining modules separate:
- Cellular sheaf Laplacian consistency;
- Kuramoto phase-binding;
- bidirectional means-ends planner and finite Neumann successor approximation;
- hippocampal reverse SWR replay and Fisher-weighted consolidation.

No module is wired into the default model until isolated tests and task-level
ablation results justify integration. No language-quality, energy, latency,
or human-level cognition claim is made by these reference components.
