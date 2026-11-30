# QZ1 Advanced Brain and Experience Learning

## Upgrade boundary

The advanced package is an in-place upgrade of the existing Drive QZ1 Brain+Memory package. Its original 39,989,240-parameter base checkpoint remains present and byte-for-byte unchanged. The advanced checkpoint wraps those base weights and adds initialized adapters. The total advanced parameter count is recorded from the actual instantiated model and is greater than the base count.

## Integrated forward components

The active advanced forward graph contains:

- the original 16-layer attention-free recurrent QZ1 base;
- a causal four-byte local patch feature encoder (same 272 token IDs, no token-count reduction);
- top-k SparseBankDeltaMemory;
- PowerLawMultiPoleMemory;
- a fixed-capacity Hopfield episodic cache;
- bounded BidirectionalMeansEndsPlanner;
- ACCConflictMonitor;
- environment action logits (north/east/south/west/wait) and a scalar value head.

All per-session memory state is explicitly caller-owned. The virtual environment remains a separate package, so the model does not depend on environment code.

## Verified GridWorld experiment

The separate qz1_simulation package contains a deterministic, bounded grid navigation environment. It returns textual observations, five discrete actions, rewards, collisions, goal termination and step-limit truncation. The experiment runner uses the QZ1 action/value heads, stores transitions in the bounded Reverse SWR replay buffer and saves model/optimizer/replay checkpoints under the existing Drive training workspace.

The runner chooses CUDA when available and otherwise uses CPU. CUDA uses BF16 autocast if supported, otherwise FP16 autocast with GradScaler. Explicit CUDA selection fails when CUDA is unavailable. TPU is not enabled by this runner; it must not be selected until dedicated backend, recurrent-state, optimizer and checkpoint-resume tests pass.

Example command after the Drive package migration:

    python scripts/train_qz1_advanced_gridworld.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --device auto --optimizer muon5sym --episodes 1000 --resume

Muon5Sym is a reference optimizer with AdamW fallback groups. This experiment does not establish that it is faster or better than AdamW. The GridWorld is a small controlled task, not evidence of general-world understanding.

## Replay and consolidation

The advanced model exposes bounded experience recording and reverse lambda-return / TD-priority computation. Experiences are stored in the training workspace, not in the immutable model package. Replay is not an autonomous sleep scheduler and does not silently change weights. Any later Fisher-weighted consolidation must be a separately invoked training stage with privacy/provenance review, disjoint held-out anchor evaluation, and atomic checkpoint promotion/rollback.

## Language training and remaining work

The existing CPU Stage-1 trainer is base-only and must not be run against the advanced package. The upgrade writes a versioned advanced training configuration and backs up the old base-only config. A full advanced language-pretraining runner, broad pinned English corpus import, advanced conversation fine-tuner, full RL/replay consolidation schedule, multimodal audio/vision adapters, chunkwise-parallel recurrence and production QAT/export are follow-on work; this migration does not claim those stages are complete.

The Colab upgrade only migrates and verifies the Drive package. It does not train any weights. The advanced adapter weights are initialized, not trained, after migration.
