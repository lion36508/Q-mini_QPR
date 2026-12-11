# V2 reverse SWR replay and Fisher sleep reference

## Reverse replay

`HippocampalReverseSWRReplay` is a bounded ring buffer of at most 128 detached
CPU transitions. It computes reverse lambda returns, TD-error priorities,
and normalized importance weights. It stores typed state/action/reward/value
records; it does not run generated code or schedule autonomous sleep.

## Fisher-weighted five-symbol consolidation

`FisherSleepConsolidator` maintains per-parameter diagonal Fisher values and
shadow residuals. Its policy-gradient update uses the positive ascent sign.
A residual commit occurs only when a coordinate crosses the configured
fraction of its positive scale; stochastic rounding is bounded to the
representable five-symbol interval. For committed coordinates, shadow
residuals preserve parameter-plus-residual conservation.

The caller supplies gradients, advantages, importance weights and calibrated
scales. This does not train a policy, infer rewards, or automatically derive
Fisher values from arbitrary model gradients.

## V2 checkpoint boundary

The V2 replay snapshot identifier is
`qz1-v2-reverse-swr-v1`. V1 identifiers are rejected by the V2 reader.
This is deliberately a new V2 state schema, not an implicit V1 migration.
Fisher state is owned by the V2 consolidator instance and must be checkpointed
with the same V2 run/config identity by the future V2 training system.

## Provenance and limits

Ported from frozen V1 main file `src/qz1/swr_replay.py` at
`7b260b805b5f5c874763a0c38fc98fe0fe88fb97`.

This is a standalone local-learning/consolidation reference. There is no
evidence yet that it reduces catastrophic forgetting or improves language
quality; those require controlled continual-learning benchmarks and matched
baselines.
