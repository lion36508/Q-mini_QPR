# V2 Muon-5Sym optimizer reference

## Parameter partition

Automatic classification:

- Muon: rank-2 parameters, min(shape) >= 2, and not marked _is_embedding.
- AdamW: vectors/scalars, embedding-marked tensors, and other ranks.

Explicit parameter groups must declare `kind="muon"` or `kind="adamw"`.
They are validated, not silently reclassified. Duplicate parameter membership
is rejected.

## Muon update

The implementation uses Nesterov momentum:

    B_t = mu * B_(t-1) + G_t
    G_tilde = G_t + mu * B_t

The update is computed in float32. The shorter matrix dimension is moved to
rows, Frobenius-normalized, and passed through five Newton-Schulz iterations
with a=3.4445, b=-4.7750 and c=2.0315. The original orientation is restored.
Decoupled weight decay is applied before the aspect-ratio-scaled Muon update.

## AdamW fallback and cooldown

Non-Muon parameters use decoupled AdamW with per-group betas, epsilon,
learning rate and weight decay. set_cooldown_stage(True) idempotently sets
weight_decay to zero; False restores each group's stored original value.
Cooldown state is preserved in optimizer state_dict.

## V2 provenance and limits

Ported from frozen V1 main source
`src/qz1/muon_5sym.py` at commit
`7b260b805b5f5c874763a0c38fc98fe0fe88fb97`.

This is a PyTorch reference, not a fused optimizer kernel. It does not prove
optimizer superiority, faster training or stable long-run language quality.
