# Q-Mini-LDL Reverse Replay and Fisher Sleep Commit

This module provides a bounded research reference for replay and consolidation.

## Reverse sharp-wave-ripple replay

`HippocampalReverseSWRReplay` stores at most 128 detached CPU transitions in
a fixed-capacity ring buffer. Reverse lambda returns are computed from the
latest transition backward:

`G_t = r_t + gamma * ((1-lambda) * V(s_{t+1}) + lambda * G_{t+1})`

TD errors determine proportional priorities. Samples use normalized
importance-sampling weights. The replay module stores only typed state/action/
reward/value records; it does not execute generated code or ALU instructions.

## Fisher sleep commit

`FisherSleepConsolidator` maintains diagonal Fisher estimates and a shadow
residual per tracked parameter. It reduces updates on coordinates with high
estimated Fisher importance.

The policy-gradient sign is corrected to ascent:

`Delta W = + lr * E[w_IS * A * grad(log pi)] / (F + damping)`

The negative sign in the supplied expression would move against the
advantage-weighted log-policy gradient under the usual maximize-return
convention.

A coordinate commits only after its residual reaches the configured fraction
of its positive scale. The candidate is then stochastically rounded to the
five-symbol codebook. Within the representable interval, stochastic rounding
is unbiased; the shadow residual stores the quantization error so that
`parameter + residual` is conserved across the commit.

The caller must supply calibrated scales that represent the parameter values
inside the five-symbol range. The module rejects out-of-range candidates
rather than silently clipping and claiming unbiased rounding.

## Limitations

This does not automatically train a policy, set rewards, infer Fisher
information from arbitrary optimizer gradients, or schedule biological sleep.
It is a standalone local-learning/consolidation reference. Catastrophic
forgetting reduction, language improvement, and training-efficiency claims
require controlled continual-learning benchmarks and matched baselines.
