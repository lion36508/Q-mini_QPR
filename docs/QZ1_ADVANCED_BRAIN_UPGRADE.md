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


## Cognitive trace learning (verified CALL_ALU)

The advanced cognitive trainer reuses the existing strict trace verifier. Every CALL_ALU record is executed through ExactScratchpad and an independent Python int/Fraction oracle before it can be used for training. Training and validation traces must be separate approved manifest entries with splits `cognitive_train` and `cognitive_validation`; duplicate fingerprints and train/validation overlap are rejected.

After the English conversation checkpoint is validated and promoted:

    python scripts/train_qz1_advanced_cognitive_traces.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --train-jsonl qz1-cognitive-train.jsonl \
      --validation-jsonl qz1-cognitive-validation.jsonl \
      --device auto --optimizer adamw --epochs 5 --resume

By default, the advanced language/memory backbone is frozen. The trainable parameters are the THINK/CALL_ALU/EMIT controller and exact-number feedback encoder. Verified results are teacher-forced into the ongoing advanced recurrent state after each CALL_ALU token. This avoids destabilizing the language backbone while the controller learns its typed actions. Use `--train-backbone` only as a deliberate separate experiment with a positive language-loss weight.

The best controller checkpoint is stored under `checkpoints/advanced/cognitive-best.pt`. The model package remains unchanged until promotion:

    python scripts/promote_qz1_advanced_checkpoint.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --stage cognitive

Promotion requires a completed stage, matching checkpoint SHA-256, matching architecture/manifest/tokenizer/dataset identities, finite weights, and a CPU inference probe. It creates another full model backup before updating the active package.

## Episode-aware Fisher/Q5 replay consolidation

The Reverse SWR buffer now stores an explicit terminal flag per transition. Reverse lambda returns stop at terminal episode boundaries, so returns from a later GridWorld episode cannot leak into an earlier episode. Its state format is `qz1-reverse-swr-v2`; the loader still accepts v1 replay files (which have no terminal metadata).

After a complete GridWorld run (its status must explicitly report `training_is_complete: true`), run:

    python scripts/consolidate_qz1_advanced_replay.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --device auto --batch-size 32 --eval-episodes 30

This updates only the environment action head using sampled replay policy gradients, diagonal Fisher weighting and five-symbol stochastic residual commits. It evaluates the unmodified and candidate policies on the same deterministic held-out seeds. A candidate is rejected (and rolled back in memory) if mean reward or success rate regresses beyond the configured tolerance. Rejected candidates are not promotable. Accepted candidates remain in the training workspace until explicitly promoted:

    python scripts/promote_qz1_advanced_checkpoint.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --stage replay

This is a bounded research experiment on a small navigation environment, not proof of general-world learning. The consolidation step does not update the whole language model and does not start an autonomous schedule.


## Human-reviewed English assistant data

The OASST1 importer now exports both complete alternating conversation paths and independently reviewed direct user→assistant pairs. It preserves the official train/validation tree split, deduplicates normalized examples, and applies the same English, human/non-synthetic, non-deleted, ready-for-export, zero-safety-label and conservative Detoxify filters to both sides of every pair. The final report includes complete-path and pairwise counts separately.

To prepare OASST1 in the Drive training workspace, first import it as pending review:

    python scripts/import_oasst1_english.py --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training

Inspect `oasst1_import_report.json`, especially the revision, train/validation counts, pairwise counts, and safety filters. Then explicitly approve it after review:

    python scripts/import_oasst1_english.py --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training --approve --overwrite

The approved manifest records the pinned dataset commit and SHA-256 for both JSONL files. OASST1 is described by its publisher as human-generated and human-annotated and declares Apache-2.0. The resulting number of eligible examples is determined by the reviewed data and the strict filters; the importer prints the actual count rather than assuming a target.

**Do not silently substitute synthetic stories for human assistant conversations.** The public TinyStories card describes stories generated by GPT-3.5/GPT-4 and declares CDLA-Sharing-1.0; it is not used automatically by this workflow. Any pretraining text source must be independently checked for the exact license, provenance, quality and permitted use before the manifest is approved.


## Device policy (strict)

All neural training/gradient-update stages (English pretraining, conversation fine-tuning, verified cognitive traces, GridWorld policy updates, and Fisher/Q5 replay consolidation) require CUDA. Their `--device auto` mode means “select CUDA or stop”; it never falls back to CPU. Passing `--device cpu` is rejected. CPU remains responsible for dataset cleaning/tokenization, manifest checks, model construction/packaging, integrity verification, promotion probes, simulator bookkeeping, and chat inference. TPU is not enabled.

## One-command resumable English training and promotion

The Stage-0/Stage-1 launcher below is the supported single-command path. It does not download or approve datasets; it verifies the manually approved manifests, source provenance, pinned revisions, byte counts and SHA-256 hashes before selecting CUDA. It then runs Stage 0, validates and promotes the best checkpoint into the **same** Drive model package, rebinds the training workspace, and continues with Stage 1. If a stage was already promoted it skips that stage; if it was interrupted it resumes from the matching authenticated latest checkpoint.

### Prepare the pretraining corpus

Place reviewed UTF-8 `.txt` files in separate `train/` and `validation/` folders outside the generated output directory. Use an exact source name/URL, license identifier and pinned immutable revision. First prepare a pending manifest:

    python scripts/prepare_qz1_english_pretraining.py \
      --train-dir /content/drive/MyDrive/QZ1-40M/datasets/pretraining/train \
      --validation-dir /content/drive/MyDrive/QZ1-40M/datasets/pretraining/validation \
      --output-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training/data/english_pretraining \
      --source "Exact dataset name and source URL" \
      --license "Exact license identifier" \
      --revision "Exact immutable dataset revision"

Inspect the source files and `pretraining_manifest.json`. Only after checking provenance, license, quality, and train/validation independence, rerun with `--approval APPROVE`. Never enter an approximate or guessed license.

### Prepare English OASST1 conversations

First import OASST1 as pending review:

    python scripts/import_oasst1_english.py \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training

Inspect `oasst1_import_report.json` and copy its exact `dataset_revision`. Then approve that same pinned revision—not a moving `main` branch:

    python scripts/import_oasst1_english.py \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --revision "PASTE_THE_EXACT_DATASET_REVISION_FROM_THE_REPORT" \
      --approve --overwrite

### Run Stage 0 + Stage 1 together

Run from the repository root after both manifests show `approved`:

    python scripts/run_qz1_advanced_language_pipeline.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --device auto --optimizer muon5sym \
      --stage0-steps 100000 --stage1-steps 5000 \
      --stage0-batch-size 4 --sequence-length 512 --chunk-size 128

The target step counts are absolute targets, so a second run does not repeat completed steps. The launcher verifies/promotes each best checkpoint before advancing. CUDA is mandatory for forward/backward and optimizer updates; if Colab does not supply a GPU, the launcher stops before starting training. All manifest and package work stays on CPU. CUDA is preferred; CPU training fallback is supported. TPU is not enabled until a dedicated torch_xla backend and checkpoint tests pass.


## CPU-only held-out validation

Every advanced neural training script now keeps a CPU evaluator copy alongside the CUDA training model. Train/validation loss, cognitive trace accuracy, GridWorld held-out episodes and replay before/after policy comparisons run on CPU. The CUDA model is reserved for training forward/backward, gradient calculations, and optimizer/Fisher updates. This makes the device split explicit rather than assuming that the selected training device should also run validation.
