# Muon-5Sym optimizer reference

## Parameter partition

Automatic classification is intentionally small and explicit:

- Muon: rank-2 parameters, min(shape) >= 2, and not marked _is_embedding.
- AdamW: vectors/scalars, embedding-marked tensors, and all other ranks.

Explicit parameter-group dictionaries must declare kind='muon' or kind='adamw'.
They are validated rather than silently reclassified. A parameter may occur in
only one group.

## Muon update

The implementation uses Nesterov momentum:

    B_t = mu * B_(t-1) + G_t
    G_tilde = G_t + mu * B_t

The update is cast to float32 and the shorter matrix dimension is moved to
rows. Frobenius normalization uses norm + 1e-7. Five Newton-Schulz iterations
use a=3.4445, b=-4.7750 and c=2.0315:

    A = X @ X.T
    X = a*X + (b*A + c*(A@A)) @ X

The original orientation is restored. Decoupled weight decay is applied
before subtracting lr * sqrt(max(1, original_rows/original_columns)) * X.

## AdamW fallback

Non-Muon parameters use decoupled AdamW with independent per-group betas,
epsilon, learning rate and weight decay.

## Cooldown

set_cooldown_stage(True) idempotently sets each group's weight_decay to zero.
set_cooldown_stage(False) restores each group's stored original value. The
cooldown flag and per-group metadata are preserved in optimizer state_dict.

## Limitations

This is an educational PyTorch reference. It is not a fused optimizer kernel,
does not prove lower training loss than AdamW in general, and has no hardware
throughput claim. The current tests verify local update algebra, group
partition, deterministic regression and state round-trip; they do not establish
optimizer superiority or long-run training stability.
