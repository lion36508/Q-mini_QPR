# Four-stage training plan for QZ1 — Phase 2+

## Scope and separation

The standalone non-verbal Brain is defined in the Phase-1 contract. This
training plan does not add an environment, simulator, Gym wrapper, task rules,
or world-specific reward code to that Brain.

Language is an opt-in Phase-2 adapter in qmini.bridge. The Brain remains a
numeric recurrent module. Stage-specific trainers may connect a tokenizer and
LanguageBridge to it, but the Phase-1 model does not import or instantiate
those components.

## Correct framing: recurrent training is not simply "sequential vs parallel"

A causal Transformer can compute training positions in parallel under a
triangular causal mask. A recurrent state-space or delta-memory model instead
has a temporal state dependency; the reference QZ1 implementation currently
executes recurrent updates left-to-right. Some affine recurrences can be
parallelized with an associative scan, but this repository's Block-Cayley
update is not yet an optimized scan kernel. Therefore:
- chunked training is primarily a memory/credit-assignment choice, not proof
  that recurrent training is universally faster;
- the hidden state is carried from one chunk to the next;
- truncating backpropagation detaches that state, so gradients do not cross
  the chosen truncation boundary even though forward memory continues;
- chunk size, throughput, peak memory and long-context quality must be measured
  against sequential and any scan-based reference.

The previous claim that ordinary causal Transformer training necessarily
"throws the entire text in at once" is too broad. The meaningful distinction
is recurrent state semantics, not whether all training tokens can be evaluated
in one accelerator call.

## Stage 1 — language bridge and fast recurrent memory

Implemented starter: qmini.bridge.training.LanguageBridgeTrainer.

The trainer accepts dense token batches plus optional conversation-reset flags.
It:
1. embeds the current token chunk with LanguageBridge;
2. builds a numeric SensoryPacket using zero-valued action/vitals/ALU channels;
3. runs QZ1CognitiveBrain left-to-right and reads its latent_state;
4. decodes latent states to vocabulary logits;
5. predicts each next token, including the token immediately across a chunk
   boundary;
6. carries recurrent memory into the next chunk and detaches it for TBPTT;
7. performs one optimizer update after accumulating chunk gradients.

A reset at target position t masks the prediction from the prior conversation
and causes the Brain to clear recurrent state before consuming that token.
Each independent row can contain multiple conversations when reset markers
are correct.

Stage-1 guardrails require multi-pole, neuromodulatory, topological and contact
modules to be disabled. Motor, next-state, ACC, executive and ALU-controller
heads are frozen; the shared recurrent representation and language bridge are
trained by next-token cross-entropy. This prevents randomly initialized policy
heads from being treated as useful behavior.

The first trainer intentionally rejects padded batches. The Brain does not yet
have a row-wise valid-token state-freeze contract, so a loss mask alone would
not stop padding from changing recurrent state. Length-bucket or pack examples
without padding. The trainer supports explicit reset markers between
conversations and preserves cross-chunk target alignment.

### Stage-1 acceptance gate

- loss is over next-token targets only, with one target token masked at each
  conversation boundary;
- cross-chunk next-token targets are included exactly once;
- recurrent state is passed forward but detached at each chunk boundary;
- finite gradients reach the bridge and recurrent representation;
- frozen action/policy/controller parameters remain unchanged;
- checkpoint save/load rejects Brain, bridge, tokenizer or dataset mismatch;
- held-out perplexity, bytes/token and context-length retrieval are measured
  before Stage 2 is enabled.

A saved Stage-1 checkpoint is a language-model initialization, not proof that
the controller, ALU, or motor policy has learned anything.

## Stage 2 — supervised reasoning and exact ALU traces

Planned, not yet implemented as a Brain-specific trainer.

A trace record should contain token-aligned and independently verified fields:
- THINK, CALL_ALU or EMIT action target;
- opcode and source/destination register targets for CALL_ALU;
- exact ALU input registers and exact output value;
- typed encoding of the ALU result to feed into the next SensoryPacket;
- final language target and a mask identifying which positions have labels.

Generate arithmetic traces through the closed qz1.scratchpad.ExactScratchpad
opcode set, then independently verify every result with Python integers and
fractions (or a second exact implementation). Reject invalid programs,
overflow/resource-limit violations and unsupported natural-language requests;
do not generate executable Python or shell traces.

Training is teacher-forced: the verified controller decision and the exact
ALU result are supplied at the appropriate next step. Use separately
normalized losses for action, opcode, each register field and language tokens.
A missing target must be masked rather than treated as class zero. The exact
ALU is a deterministic tool outside the gradient graph: cross-entropy trains
the choice to call it and the command fields, not the internals of rational
arithmetic.

Required gates include command accuracy, register-binding accuracy, exact
result match, invalid-command rejection, ALU feedback timing, language
quality, and a no-ALU baseline. Train/test splits must be by underlying
problem template and operands, not merely by randomized rows.

## Stage 3 — verified rejection sampling

Planned, not yet implemented.

Only run after Stage 2's supervised controller passes its exactness gates.
For each held-out prompt, generate a bounded number of candidate trajectories
with a strict maximum THINK count and a strict maximum ALU-call count. Keep a
candidate only when an independent verifier accepts the final answer and the
trace is valid.

For arithmetic, verification can compare exact integers/Fractions against the
scratchpad. For broader logic, the evaluator must be a separately authored
test/oracle; model self-confidence is not ground truth. Avoid selecting only
short traces: use a declared objective balancing correctness, tool cost and
bounded compute, then report accuracy-versus-compute curves. Rejection samples
must not come from the held-out evaluation set.

ACC/uncertainty and neuromodulatory controls should be enabled through staged
ablations only after their base heads are supervised and calibrated. Compare
against frozen-controller and fixed-depth controls. A useful uncertainty
estimate requires calibration metrics (for example, reliability/ECE and
risk-coverage), not just a bounded scalar output.

## Stage 4 — online fast memory and anchored slow consolidation

Partially supported by the existing recurrent state and PlasticityHook; an
end-to-end language/Brain sleep scheduler is not implemented.

Fast memory is an explicit recurrent state. It can incorporate the current
stream's learned key/value associations during forward processing; it is not
a permanent parameter update and must not leak between conversations unless
the caller deliberately persists the state. A user correction can affect the
current stream only to the extent that the trained representation maps it to
useful memory keys/values.

Slow consolidation must use a verified wake/replay record and a declared
learning signal. The current PlasticityHook expects policy log-probability
gradients, advantages/importance weights (or replay-derived returns), scales,
and an anchor evaluator. It does not automatically convert arbitrary chat
text into trusted policy gradients or decide what should become permanent.

Before a sleep commit:
- evaluate a diverse immutable anchor set, separated from the wake/replay set;
- snapshot the complete trainable parameter and Fisher/shadow-residual state;
- attempt a bounded update;
- re-evaluate exactly the same anchor protocol;
- rollback model and Fisher state on failure or evaluator exceptions;
- record before/after metrics and all fingerprints.

An anchor gate only protects measured anchor performance under the chosen
evaluator and tolerance. It cannot guarantee zero forgetting on all possible
tasks. Monitor held-out regressions, calibration, behavior and data leakage.

## Global rules

1. Freeze and hash every phase checkpoint before opening the next phase.
2. Keep tokenizer, dataset, config and source fingerprints in each checkpoint.
3. Separate conversation/session reset from document padding and optimizer
   boundaries.
4. Never train tool decisions from model-generated labels without an
   independent verifier.
5. Use independent test splits and exact task oracles where available.
6. Keep Stage 1 language training separate from Phase-1 Brain imports.
7. Report model quality, controller quality, ALU exactness and memory behavior
   as separate metrics; do not infer one from another.

## Current implementation status

| Item | Status |
|---|---|
| Standalone non-verbal Brain and sensory/motor socket | Phase-1 PR #32 |
| LanguageBridge kept as separate opt-in adapter | Implemented |
| Brain latent state exposed to adapter | Implemented on Phase-2 branch |
| Chunked next-token training with recurrent state carry | Implemented on Phase-2 branch |
| TBPTT detach at chunk boundaries | Implemented on Phase-2 branch |
| Conversation-boundary reset and cross-chunk target masking | Implemented on Phase-2 branch |
| Dense-batch padding rejection | Implemented guardrail |
| Strict Stage-1 checkpoint fingerprints and atomic save | Implemented on Phase-2 branch |
| Brain-specific supervised THINK/CALL_ALU/EMIT trace trainer | Not implemented |
| Exact ALU result feature bridge and trace verifier | Existing primitives; Brain-specific wiring pending |
| Rejection sampling and independent candidate evaluators | Not implemented |
| End-to-end online-to-sleep scheduler | Not implemented |
| Trained language checkpoint, quality report and deployment benchmark | Not available |

This plan is an engineering roadmap, not a claim that the four training stages
have already produced a trained assistant.


## Integrated QZ1 40M implementation status

The integrated `QZ1BrainMemory40M` path is separate from the earlier `qmini` non-verbal Brain / LanguageBridge path described above. The current CPU-first implementation in `qz1_training` has these additional capabilities:

| Stage | Current 40M implementation | Remaining gate |
|---|---|---|
| Stage 1 | CPU FP32 language trainer, 128-token TBPTT chunks, recurrent memory carry, assistant-only next-token loss, held-out validation, strict resume | Approved English train/validation corpus and completed measured run |
| Stage 2 | ExactScratchpad + separate Python int/Fraction oracle; token-aligned action/opcode/register supervision; teacher-forced exact-number memory injection after CALL_ALU; strict-resume Stage-2 checkpoint | Curated human-checked trace corpus; split by problem template; command/operand/result accuracy; boolean feedback encoder |
| Stage 3 | Bounded 4–8 candidate rejection helper with max THINK/ALU budgets and mandatory independent verifier | Model-native structured trajectory generator, broader independent logic verifiers, calibration and accuracy-vs-compute curves |
| Stage 4 | CPU diagonal-Fisher replay consolidation, disjoint prompt-fingerprinted anchors, before/after anchor gate and full rollback | Explicit online replay collection and caller-controlled wake/sleep scheduling; long-running forgetting/regression evaluation |

The Stage-2 trace format expects `input_ids` plus explicit token-position labels. The verifier executes each ALU operation in the closed scratchpad and checks the answer against a separate exact Python oracle before the trainer will accept it. The current numeric feedback encoder supports integers and rational values, but not boolean result injection.

The Stage-3 helper is deliberately generator-agnostic. The existing 40M chat wrapper still generates ordinary text; it does not yet emit a structured multi-step candidate trace suitable for rejection sampling. Do not describe Stage 3 as end-to-end autonomous reasoning.

The Stage-4 consolidator is an explicit operation over caller-supplied replay and anchor batches. It is not a hidden online scheduler. It snapshots trainable parameters and Fisher state, rejects overlapping wake/anchor prompts, measures the same anchors before and after, and restores the full snapshot when the allowed anchor-loss increase is exceeded.

All four stages still require real, licensed data and a completed CPU training run. A passing CI suite establishes implementation contracts only; it does not establish useful conversational quality, controller accuracy, mobile performance or absence of forgetting.
