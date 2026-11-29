# Phase 1 — Standalone non-verbal QZ1 Brain

## Status and boundary

The Phase-1 package exposes a numeric sensory/motor interface and a recurrent
non-verbal model. It contains no environment, simulator, Gym wrapper, game
rules, task-specific reward function, dataset generator, tokenizer, or
language-model head. Environment adapters belong outside this package.

This is an executable research architecture, not a trained autonomous agent.
The repository does not provide a licensed experience corpus or a trained
Brain checkpoint. Passing the standalone tests proves interface, reset,
causality, numerical, and optimization mechanics on controlled tensor inputs;
it does not prove that the Brain has learned physical laws, general intelligence,
safe exploration, or useful motor behavior.

## Public interface

    import torch

    from qmini.core.interface import BrainConfig, SensoryPacket
    from qmini.core.qz1_brain import QZ1CognitiveBrain
    from qmini.training import BrainPredictiveTrainer

    config = BrainConfig(
        d_obs=12,
        d_act=4,
        d_vit=3,
        d_alu=8,
        d_model=64,
        num_layers=2,
        num_heads=4,
        key_dim=8,
        value_dim=8,
    )

    brain = QZ1CognitiveBrain(config)
    trainer = BrainPredictiveTrainer(brain)

    packet = SensoryPacket(
        obs=torch.randn(2, 16, config.d_obs),
        prev_action=torch.randn(2, 16, config.d_act),
        vitals=torch.randn(2, 16, config.d_vit),
        alu_feedback=torch.zeros(2, 16, config.d_alu),
        episode_reset=torch.zeros(2, 16, dtype=torch.bool),
    )
    metrics = trainer.train_step(packet)

All streams use [batch, time, configured_feature_width] floating-point
tensors. The widths are fixed by BrainConfig for one Brain instance. A
different sensor layout must be mapped to those configured widths by an
external adapter; the Brain does not infer sensor schemas or identify an
environment. Input channels should be scaled consistently by that adapter.

BrainOutput contains:
- pred_next_obs and pred_next_vit: next-step observation and vitals
  predictions;
- action_logits: motor-action scores, not an executed action;
- exec_policy: probabilities over THINK, CALL_ALU, and EMIT;
- alu_cmd_logits: typed-command field scores (op, src1, src2, dst);
- uncertainty, the caller-owned recurrent memory_state, and diagnostic
  aux_losses.

The Brain does not execute motor actions or ALU instructions. A trusted outer
runtime must decode/validate action choices and execute typed ALU commands
through an explicitly selected arithmetic component. The ALU logits are not
arbitrary code and must never be evaluated as generated Python or shell.

## Temporal prediction and self-supervised objective

At time t, the Brain emits predictions for the next observation and next
vitals. During the following time step, the absolute prediction errors for
both channels contribute to intrinsic surprise and the neuromodulatory
feedback. Before the first valid prediction in a stream, this prediction-error
part is masked off; the current-vitals stress signal remains available.

Use compute_sequence_self_supervised_loss(output, packet, valid_mask=...)
for ordinary sequence training. It aligns the output at t with the sensory
target at t+1; callers do not have to hand-shift the target tensors. The
transition is excluded when:
- either endpoint is invalid according to valid_mask (for example, padding);
- the target timestep begins a new episode (episode_reset[:, t+1]).

The loss is the sum of mean-feature Smooth-L1 errors for next observation
and next vitals, averaged over valid transitions. It uses no text labels,
task identity, external reward, or hand-written world rules. The existing
compute_self_supervised_loss(output, next_obs, next_vitals) remains available
for callers who already have exactly aligned targets.

BrainPredictiveTrainer applies AdamW, finite-loss/gradient checks, and
gradient clipping to this shifted predictive objective. Each train_step is
an independent batch: the Brain initializes its recurrent state for the batch,
and episode starts are expressed with episode_reset. This avoids silently
reusing fast states computed by an older parameter version across optimizer
updates. The trainer reports loss, pre-clipping gradient norm, valid transition
count, and optimizer step.

### Important learning boundary

This trainer updates the shared representation and next-observation/vitals
predictors. It does not provide action demonstrations or policy-gradient
targets, so predictive loss alone does not train the motor head, executive
decision head, or ALU-command head to perform useful actions. Learning which
action to take requires a separately specified and measured interaction
protocol, with the environment still outside the Brain. No default reward
formula or simulator has been inserted to conceal this missing evidence.

## Episode and recurrent-state contract

episode_reset[b, t] = True marks the first observation of a new episode for
that batch row. At that timestep the Brain:
- hard-clears recurrent memory, multi-pole memory, neuromodulator state,
  uncertainty carry, phase state, and previous predictions for that row;
- suppresses prev_action and alu_feedback because they belong to the
  preceding episode;
- retains the current observation and current vitals as valid new-episode
  input.

The clear uses an out-of-place hard selection, so a stale NaN in a supplied
state cannot survive a reset through the NaN * 0 behavior. Memory is
caller-owned and has a versioned schema (qmini-brain-memory-v2), including
the last predicted observation and last predicted vitals. A v1 memory mapping
is rejected rather than silently interpreted as v2. Create a fresh state with
brain.initial_memory_state(batch_size) when starting a new stream.

The recurrent model processes time from left to right. Future observations are
not inputs to earlier outputs. The standalone causality test changes the
future portion of an observation sequence and checks that earlier predictions,
policy scores, ALU scores, and uncertainty remain unchanged.

## Components and ablation defaults

The baseline Brain reuses the repository's attention-free QMiniLDL blocks and
Block-Cayley recurrent memory, two-compartment dendritic processing,
neuromodulation, ACC conflict monitor, and three-way executive policy.
Multi-pole memory, topological planner/Kuramoto/sheaf processing, and contact
refinement are separately configurable ablations. Optional components should
be retained only when an isolated test and a controlled evaluation show that
they help.

The LanguageBridge lives in qmini.bridge and is not imported or
instantiated by QZ1CognitiveBrain. BrainConfig(enable_language_bridge=True)
is rejected. Phase 1 does not embed tokens, decode language, or train a text
model.

## Fast and slow plasticity

The returned recurrent memory is the fast, caller-carried state. The optional
PlasticityHook wraps the existing reverse-SWR replay and Fisher/Q5
consolidation utilities. Sleep consolidation is explicit, not automatic: a
caller must provide experience gradients and scales (plus replay-derived or
direct advantage/importance data) and an anchor evaluator/batch. The hook does
not create trajectories, infer rewards, schedule sleep, or claim biological
equivalence. Its anchor rollback gate protects the parameter update relative
to the supplied anchor evaluator; it is not a formal guarantee against every
possible form of forgetting.

## Required evidence before claiming completion

A Phase-1 build should keep passing:
1. environment-import isolation and variable configured input dimensions;
2. future-token causality;
3. row-wise episode reset, including contaminated prior state;
4. zero/extreme-input numerical and finite-gradient tests;
5. shifted next-step loss with padding and episode-boundary masking;
6. an actual optimizer update from a sensory-only batch;
7. fast-state continuation and the explicit slow-consolidation rollback test.

Passing these tests establishes engineering contracts only. Before claiming
self-directed learning or deployment readiness, add licensed and reproducible
experience data, evaluate held-out dynamics and action outcomes, verify
exploration/safety externally, measure forgetting under sequential tasks, and
profile real runtime cost. Do not describe random-tensor tests as learned
world knowledge.
