# QZ1 V2 architecture — single-agent 50M implementation

The first V2 model is a **single runtime agent with 49,992,266 trainable
parameters** (50M class). The parameter count is measured by
`SingleAgent50MCortex.parameter_count()` and pinned by a test.

The full architecture, processing order, state contract, storage boundary,
safety rules and training gates are documented in
[`SINGLE_AGENT_50M_ARCHITECTURE.md`](docs/SINGLE_AGENT_50M_ARCHITECTURE.md).

## Current executable implementation

- Attention-free, 16-block recurrent Delta cortex; width 512; 8 heads;
  64-dimensional key/value per head; SwiGLU width 1322.
- Tied byte/structural token embedding and output vocabulary projection.
- Sensory, resource/vitals and retrieved-memory context adapters.
- Caller-owned per-layer recurrent matrix states and EOS-before-write reset.
- Typed action/value/uncertainty proposal heads; no implicit action execution.
- Non-neural reflex, homeostasis and verified one-shot association modules.
- Opt-in episodic storage and high-prediction-error replay selection.

## Explicit exclusions

There is one runtime agent only. There is no second agent, multi-agent
scheduler or agent-to-agent communication in this phase. External storage is
not part of the model's trainable parameter count. The SQLite backend is a
small-scale exact reference, not a 5-TB nearest-neighbour solution.

## Evidence gates

The architecture is not trained. Tokenizer/data provenance, V2 trainer,
strict checkpoint resume, held-out language/memory/agent evaluation,
false-positive/false-negative safety evaluation, and hardware benchmarking
remain required. Architecture presence and unit tests do not establish
intelligence, generalization, faster inference or deployment readiness.
