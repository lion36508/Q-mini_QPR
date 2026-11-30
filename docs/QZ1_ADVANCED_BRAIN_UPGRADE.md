# QZ1 Advanced Brain — Safe Drive Migration

## What the upgrade does

The QZ1AdvancedBrain40M wrapper is built around the existing QZ1BrainMemory40M. It preserves the original base checkpoint and adds an advanced checkpoint which contains the original base weights plus new, separately initialized adapters.

Integrated in the advanced forward graph:

- causal four-byte local patch features (the 272-token byte tokenizer and sequence length remain unchanged);
- SparseBankDeltaMemory with top-k bank routing;
- PowerLawMultiPoleMemory with bounded multi-timescale state;
- HopfieldCache for fixed-capacity episodic retrieval;
- BidirectionalMeansEndsPlanner with a bounded latent-step count;
- ACCConflictMonitor for output ambiguity / state disagreement telemetry;
- bounded HippocampalReverseSWRReplay storage exposed through explicit record/export methods.

The virtual environment remains an external adapter by design. The model package itself does not embed a simulator, and replay does not autonomously update weights. Image input expects normalized RGB tensors [B,3,H,W]; audio input expects normalized mono waveforms [B,S] (the caller is responsible for sample-rate conversion). Paired image/audio-language data and sensory evaluation are still required before claiming useful perception.

## Drive migration

Run:

    python scripts/upgrade_qz1_40m_advanced_package.py --model-package PATH --training-dir PATH

The script:

1. verifies the existing immutable package;
2. preserves a timestamped full backup;
3. builds the advanced model on CPU while retaining old base weights;
4. checks the advanced checkpoint for finite parameters;
5. updates model package checksums and verifies the staged package;
6. atomically swaps the model directory;
7. rebinds the existing workspace manifest while preserving datasets and checkpoints;
8. refreshes the optional ZIP copy after successful directory verification.

The original initial_checkpoint.pt remains byte-for-byte present. If Stage 1 has already recorded progress and its latest checkpoint hash matches training_status.json, those trained base weights are migrated into the new advanced checkpoint. If progress is reported but its checkpoint is missing, corrupt, or incompatible, migration stops without replacing the model.

The operation is idempotent: after a successful package swap, a rerun verifies the advanced package and repairs the workspace binding if needed. The prior base-only training_config.json is backed up and replaced with qz1-advanced-training-config-v1 so the old CPU-only Stage-1 launcher refuses to resume against the expanded graph. Dataset files and old checkpoints remain in place; the advanced trainer must use a new architecture fingerprint and its own checkpoint directory.

## Training status and limitations

The advanced checkpoint is **initialized, not trained**. It preserves the base weights and initializes the new adapters. The current CPU-only Stage-1 trainer does not train this advanced wrapper; do not use that legacy launcher against the advanced checkpoint. A matching GPU-capable advanced trainer and the environment/replay training stages must be validated before any training run is started.

The package records both the 39,989,240-parameter base count and the actual expanded parameter count. No 40M ceiling is falsely claimed for the expanded graph. No 4x token reduction, guaranteed speedup, human-like feelings, or performance superiority is claimed.
