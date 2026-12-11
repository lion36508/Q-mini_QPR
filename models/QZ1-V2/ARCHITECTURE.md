# QZ1 V2 architecture — design gate

This document is deliberately a design gate, not a claim that a new
architecture has already been implemented.

## Objective

Build a successor model that can be measured against the frozen V1 reference.
"Better" must be demonstrated on agreed held-out tasks and resource budgets,
not inferred from a larger parameter count or a longer list of components.

## Required design decisions

Before implementation, specify:

- target use cases and measurable language/reasoning/interaction tasks;
- parameter budget and exact parameter-count ledger;
- causal backbone and recurrent-state shape/lifecycle;
- memory mechanism and bounded-state/compute analysis;
- tokenizer vocabulary, special-token contract and data provenance;
- training objectives, curriculum, optimizer and checkpoint-resume contract;
- CPU/GPU/TPU execution targets and precision policy;
- inference API, reset behavior and serialization format;
- safety/authorization boundaries for any agent or tool runtime.

## V1 technologies to evaluate, not assume

The frozen V1 snapshot contains Q-Mini-LDL/Cayley-Delta recurrent memory,
multi-pole memory, QZ1 Brain prediction, neuromodulation, dendritic processing,
ACC conflict monitoring, topological/sheaf/Kuramoto components, planning,
exact ALU interfaces, SWR/Fisher replay, tokenizer/training code and agent
runtime scaffolding. Some useful work also exists only on merged feature branches;
record its exact source commit rather than treating it as part of frozen main.

Each candidate must be tested independently and in combinations. V2 may
reuse, redesign or reject it. No component becomes part of the V2 baseline
solely because it exists in V1.

## Acceptance gates

1. Architecture contract and parameter ledger reviewed.
2. Unit and property tests for each numeric primitive.
3. Future-token isolation and episode/conversation reset tests.
4. Forward/backward, finite-gradient and checkpoint round-trip tests.
5. Training-resume equivalence and data-leakage checks.
6. Held-out baseline comparison with documented seeds and metrics.
7. CPU inference and target-accelerator measurements.
8. Reproducible model card, manifest, checksums and release artifacts.

V2 remains experimental until every applicable gate is passed.
