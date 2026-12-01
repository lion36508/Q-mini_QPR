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


## English pretraining and conversation fine-tuning

### Prepare a reviewed raw-text corpus (CPU)

Place plain UTF-8 .txt files in separate train and validation directories under the Drive datasets folder. Keep the original source distribution and license information available for inspection. Example:

    python scripts/prepare_qz1_english_pretraining.py \
      --train-dir /content/drive/MyDrive/QZ1-40M/datasets/pretraining/train \
      --validation-dir /content/drive/MyDrive/QZ1-40M/datasets/pretraining/validation \
      --output-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training/data/english_pretraining \
      --source "Exact dataset name and source URL" \
      --license "Exact license identifier" \
      --revision "Pinned dataset revision or content version"

The first run produces a pending-review manifest. Inspect the source license, train/validation split, sample text and SHA-256 report. Only then rerun the same command with `--approval APPROVE`. The script never downloads corpora or guesses their license.

### Train on the available accelerator

The trainer selects CUDA when available and otherwise uses CPU. CPU handles file reading, sampling, validation orchestration and checkpoint storage; neural forward/backward and optimizer updates run on the selected device. CUDA selects BF16 when supported, otherwise FP16 with GradScaler. Explicit CUDA selection fails rather than silently falling back. TPU is not enabled until a dedicated backend passes recurrence and checkpoint-resume tests.

    python scripts/train_qz1_advanced_language.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --stage pretrain --device auto --optimizer muon5sym \
      --batch-size 4 --sequence-length 512 --chunk-size 128 \
      --steps 100000 --resume

This is 204.8 million nominal input tokens at batch-size 4 and sequence length 512; the exact supervised-token count is reported by the trainer. It is a target, not a claim that training has completed.

After the best Stage-0 checkpoint passes validation, fine-tune on the already-approved English OASST1 files:

    python scripts/train_qz1_advanced_language.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --stage conversation --device auto --optimizer muon5sym \
      --batch-size 1 --chunk-size 128 --steps 5000 --resume

Unless explicitly disabled, the conversation stage initializes from the best Stage-0 checkpoint when it exists. It uses the approved OASST1 manifest and split audit.

### Promote the validated weights into the active Drive model

After conversation training reports status=completed and a finite held-out validation loss, promote that best checkpoint:

    python scripts/promote_qz1_advanced_checkpoint.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --stage conversation

Promotion verifies checkpoint hash, architecture, data/tokenizer fingerprints, validation record and a CPU inference probe. It makes a timestamped model-package backup, writes a separate active best checkpoint, refreshes package SHA-256 metadata, and updates the workspace binding. The original base initialization remains in the package. The training optimizer state remains outside the immutable model package.
