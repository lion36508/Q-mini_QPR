# QZ1-CGCM — Contact-Gauge Cognitive Manifold

## Purpose

QZ1-CGCM is the unified model entry point for the existing QZ1 research
components. It composes the current QMiniLDLV4 language-model/runtime with
Cayley multi-pole memory, means-ends planning, dendritic coincidence,
Kuramoto phase binding, cellular-sheaf consistency, contact dynamics,
neuromodulatory gain control, ACC conflict monitoring, exact ALU execution,
and explicit SWR/Fisher training tools.

The existing QMiniLDLV4 implementation and its checkpoint format are not
replaced. A CGCM checkpoint is identified separately as
qz1-cgcm-unified-v1. A legacy v4 state dictionary can be loaded into the
embedded base with load_base_state_dict; it is not silently treated as a
complete CGCM checkpoint.

## Minimal construction

Use the actual vocabulary size of the trained QZ1 tokenizer.

~~~python
from qz1.qz1_unified_manifold import QZ1CGCMConfig, QZ1UnifiedManifoldLM
from qz1.v4 import QMiniLDLV4Config

base = QMiniLDLV4Config(
    vocab_size=tokenizer_vocab_size,
    model_dim=128,
    num_layers=2,
    num_heads=4,
    key_dim=32,
    value_dim=32,
    power_law_poles=0,
)
config = QZ1CGCMConfig(base=base, multipole_count=4)
model = QZ1UnifiedManifoldLM(config)

output = model(input_ids, labels=input_ids, return_states=True)
output.joint_loss.backward()
~~~

## Forward graph

1. The existing QMiniLDLV4 processes tokens with its causal recurrent core and
   cognitive controller.
2. A second, explicitly returned recurrent bank runs one BlockCayleyDeltaMemory
   per log-spaced rate. Its pole states are independent and caller-owned.
3. The log-grid mixture uses weights proportional to lambda**gamma. This is
   the transformed quadrature weight for a log grid, since
   d(lambda)=lambda*d(log(lambda)).
4. The bidirectional means-ends planner produces a per-token bridge state.
   The two-compartment dendrite combines bottom-up token state with that
   planner context.
5. Four per-token concepts enter Kuramoto phase binding and the existing
   edge-specific cellular sheaf. Circular phase gates are passed directly as
   the sheaf's edge weights, then held fixed together with restriction maps
   during the diffusion segment. Their gradients remain connected to the
   oscillator phases. Every returned phase-binding tensor preserves the
   leading [batch, time] dimensions.
6. A contact Hamiltonian flow refines each token state toward the planner
   state. It integrates qdot=p, pdot=-(q-goal)-gamma*p and
   Sdot=0.5*mean(p**2)-0.5*mean((q-goal)**2)-gamma*S with RK4.
7. Neuromodulatory gain control advances from left to right over the token
   sequence before the multi-pole memory update. ACh scales the bounded alpha
   ceiling (retention/attention), NE soft-resets that ceiling, and DA/NE affect
   plasticity and the beta write gate. The alpha signal scales each learned
   local decay gate, while beta shifts each learned write gate inside [0, 2].
   Local gates remain trainable; ACh/NE/DA modulate rather than replace them.
   The final controller output, ACC conflict energy and cognitive energy
   report are computed from the refined states.
8. The existing v4 final normalization and vocabulary head produce logits.
   Labels retain the repository's next-token shift: logits at t predict
   labels at t+1.

No self-attention is introduced. The planner, dendrite, topology and contact
operators act independently at each token position; temporal state is carried
by causal recurrent memories and the left-to-right neuromodulator update.

## Recurrent state

When return_states=True, the output includes:
- states: original v4 Cayley memory state per layer;
- power_law_states: original optional v4 power-law branch state per layer;
- multipole_states: one Cayley-Delta state per CGCM pole;
- neuromodulation.final_state: the final fast/slow error and variance state.

Pass the returned memory states into the matching initial-state arguments for
the next chunk. Pass neuromodulation.final_state as initial_neuromod_state.
For exact chunk-equivalence, also pass
`initial_previous_uncertainty=previous_output.neuromodulation.final_previous_uncertainty`.
The final fast/slow error and variance state is passed through
`initial_neuromod_state`.

## Checkpointing and training objective

`checkpoint_payload()` returns a CGCM-only payload containing a strict
configuration fingerprint and the full model state. Its extra state includes
the exact ALU register file, internal agenda and halting controller, reverse-
SWR replay buffer and optional Fisher state. Exact integers and fractions are
stored as primitive records so the checkpoint does not require untrusted
custom Python globals to restore ALU registers. `load_checkpoint_payload()`
rejects a different configuration or a legacy v4 checkpoint. To intentionally
initialize only the embedded v4 component from an old QZ1-v4 state dictionary,
call `load_base_state_dict()`.

The existing `QMiniLDLTrainer` can train this model directly. Its batch
contract remains `input_ids`, optional `labels`, and optional
`CognitiveTargets`; requiring controller targets remains the trainer's
default. The training `joint_loss` combines next-token cross-entropy, optional
supervised cognitive-controller loss, and the mean unified cognitive energy
multiplied by `QZ1CGCMConfig.cognitive_energy_weight` (default 0.001).
Set that weight to zero to disable the energy term explicitly.

Contact damping is trainable but bounded to (0, 2). The contact Hamiltonian
uses Euclidean sum norms consistently in both its momentum equation and
contact action equation; it is numerically integrated by RK4. Both the
refined q state and the bounded contact-action coordinate feed the model's
hidden state through separate residual paths, so the action coordinate is
not a diagnostic-only output.

## Exact ALU

The runtime wraps the existing ExactScratchpad and closed typed opcode set.
Its default CGCM integer budget is 256 bits. It has no shell, filesystem,
network, or arbitrary-code execution. A CALL_ALU decision is decoded through
the existing fail-closed v4 controller contract. Integer and Fraction results
use the exact-number digit encoder; boolean results use a separate typed
boolean embedding. ALU result values remain exact in the scratchpad and their
neural feature representations are learned approximations. Results can be
injected into both the base and CGCM recurrent memories.

## SWR and Fisher sleep

record_wake_transition stores state, action, reward, value and next_value in
the existing bounded reverse replay. sample_sleep_replay returns reverse
lambda-returns and importance weights. consolidate_sleep applies the
existing advantage-weighted Fisher/Q5 update. It is never called by forward()
or ordinary inference.

An optional anchor_loss_fn activates an atomic rollback barrier. If the
anchor loss rises beyond maximum_anchor_increase, model parameters and Fisher
state are restored before retrying at half learning rate. If every attempt
fails, the original model and Fisher state are restored.

## Mathematical scope and limits

- Each Cayley pole uses the repository's 2x2 closed-form rational Cayley
  transport in floating-point arithmetic. It is not exact rational-number
  arithmetic.
- The pole mixture is a finite log-grid approximation over the configured
  rate interval, not an exact infinite power-law kernel.
- Sheaf energy monotonicity applies only to the individual diffusion call
  with frozen maps and weights. Phase gates are computed from the current
  token-local oscillator phases; they do not prove semantic correctness.
- Contact action is integrated numerically by RK4. The learned damping
  parameter remains differentiable; no claim of an exact closed-form flow
  or exact floating-point conservation is made.
- The local Cayley-Delta contraction bound does not prove that the complete
  nonlinear model is globally contractive.
- Five-symbol Q5 consolidation uses the existing stochastic quantizer and
  shadow residuals. It does not make the floating-point forward graph a
  multiplier-free integer runtime.
- The repository still requires a licensed training corpus, tokenizer
  training, verified cognitive traces, held-out evaluation and measured
  resource benchmarks before language-quality or deployment claims.

## Import boundary

This is an optional PyTorch module. Import it directly:

~~~python
from qz1.qz1_unified_manifold import QZ1CGCMConfig, QZ1UnifiedManifoldLM
~~~

It is deliberately not imported from qz1.__init__, so the standard-library
reference package remains installable without PyTorch.
