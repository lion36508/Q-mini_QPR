# QZ1 Unified Brain + Language Model

## What is being unified

QZ1UnifiedModel composes two existing, independently testable components in
one trainable PyTorch graph:

1. QZ1BrainMemory40M: the approximately 40M-parameter attention-free
   recurrent language model, with its own token-level fast memory and
   THINK/CALL_ALU/EMIT controller.
2. QZ1CognitiveBrain: the standalone non-verbal predictive Brain, with
   numeric sensory/motor sockets, recurrent memory, prediction-error signals,
   neuromodulation and optional cognitive modules.

The original components remain independently importable. The qmini package
still does not import a tokenizer, language model, simulator or Environment.
Only the opt-in qz1.unified composition imports both sides.

## Actual fusion (not checkpoint concatenation)

The two original inputs have different contracts: token IDs versus numeric
observations/actions/vitals. Concatenating their checkpoint dictionaries would
not merge their computation graphs. The unified model therefore requires an
explicitly aligned pair of [B,T] streams and adds two learned projection
paths:

- language token embeddings -> Brain latent width -> the non-verbal Brain;
- Brain latent output -> language model width -> language input embeddings.

The second path is injected before the language recurrent blocks, so the Brain
context can influence token logits and the language model's next recurrent
memory. Both projections and their residual gains are trainable.

There is no implicit timestamp matching, interpolation or synthetic data
generation. A data adapter outside both model packages must provide the same
batch/time alignment and provenance.

## Inputs and outputs

QZ1UnifiedModel accepts:
- input_ids: [B,T] and optional labels: [B,T];
- SensoryPacket with obs, prev_action, vitals, optional alu_feedback
  and episode_reset;
- optional boolean attention_mask / sensory_valid_mask;
- optional caller-owned QZ1UnifiedState.

It returns the language output and recurrent state, the full BrainOutput,
the next combined state, language loss, Brain prediction loss and weighted
combined loss. State for each branch remains caller-owned and independently
versioned.

The Brain's `episode_reset[b,t]` signal now resets both branches immediately
before processing timestep `t`: the Brain clears its fast, optional multi-pole
and neuromodulatory state; the language core clears its Block-Cayley fast
memory and optional multi-pole states. The shifted next-token objective also
masks a target at `t+1` whenever `episode_reset[b,t+1]` is true, so it never
teaches a token transition across two independent episodes. The reset uses
row-wise `torch.where` selection, which also cuts recurrent gradient flow
across the boundary. The 40M wrapper also carries optional multi-pole states
between chunks when that branch is enabled. Older v2 session snapshots that
omit this optional field remain readable for the zero-pole configuration;
a pole-enabled model rejects such an incomplete snapshot instead of silently
restarting long-timescale memory.

The current contract deliberately requires identical batch and time
dimensions and unpadded sequences. The Brain v1 path does not yet freeze its
recurrent state on arbitrary masked timesteps, so the unified model rejects
false entries in padding/validity masks rather than silently allowing padding
to contaminate memory. Use equal-length buckets and episode_reset boundaries.
If the actual experience dataset has asynchronous modalities, the external
data adapter must align them or a separately specified alignment/masking
module must be implemented and tested before use.

## Parameter count and weight loading

The unified model is larger than the original 40M branch: it includes the
complete Brain and learned cross-modal projections. The exact count must be
read from model.parameter_count() after instantiation; it must not be called
exactly 40M without measurement.

The old 40M weights can only initialize the language_model submodule after
strict architecture, tokenizer, source-revision and checkpoint-format checks.
The Phase-1 Brain weights, if later produced, initialize the brain submodule
only after its BrainConfig and state-dict schema match. There is no mathematical
or safe direct conversion between the two checkpoint dictionaries. Missing
Brain weights must remain visibly initialized/untrained.

## Training stages

1. Verify and load the available 40M language weights into the language
   submodule. Do not copy optimizer/RNG checkpoint payloads into the model.
2. Train the non-verbal branch on approved numeric experience sequences using
   the shifted next-observation/vitals objective.
3. Train the paired cross-modal projections on time-aligned text/experience
   records with both objectives visible in reports.
4. Jointly fine-tune only after component baselines pass, with separate loss
   reporting, gradient/finite checks, held-out validation and regression gates.
5. Evaluate language quality, next-state prediction, memory reset/continuation,
   cross-modal ablations, forgetting and CPU/GPU resource use separately.

Predictive sensory loss alone does not train useful motor policy actions or
ALU decisions. Those heads still require verified, separately documented
interaction/trace objectives. No Environment, simulator, reward rule or action
executor is embedded here.

## Status

This commit adds the fusion architecture and contracts only. It does not create
trained unified weights, import Drive checkpoints, manufacture experience
data, or claim model quality. Training starts only after the two source
artifacts and paired data have been validated.
