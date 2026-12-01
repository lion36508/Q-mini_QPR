# QZ1 Advanced Brain — Verified GridWorld Experience Experiment

## Boundary

The GridWorld simulator is a separate package and is not copied into the immutable model package. The Brain receives a textual observation, predicts one of five actions, and the simulator returns the next observation, reward, collision information and termination status.

## Actions and feedback

- 0 north, 1 east, 2 south, 3 west, 4 wait;
- small per-step cost, collision penalty, positive goal reward;
- fixed walls, explicit goal, bounded episode length;
- deterministic seeding for repeatable tests.

## Model integration

The advanced Brain includes trainable environment action logits and a value head. A bounded replay buffer records latent state, action, reward and value estimates. The training runner optimizes the policy/value heads and shared representation; it saves model, optimizer and replay checkpoints under the existing Google Drive training workspace.

The same advanced Brain also has trainable but untrained RGB-image and mono-waveform encoders, plus a bounded latent THINK loop. Sensory inputs are injected into the existing recurrent memory. These are architectural interfaces, not pretrained perception capabilities; paired datasets and modality-specific evaluations remain required.

## GPU/CPU execution

The simulator and file/integrity handling run as ordinary CPU-side Python. The neural trainer automatically chooses CUDA when available and otherwise CPU. On CUDA, BF16 autocast is selected when supported; otherwise FP16 autocast with GradScaler is used. Explicit CUDA selection fails when CUDA is not available. TPU is not advertised by this runner because the complete advanced recurrence, optimizer and resume path have not passed TPU-specific tests.

Run after the advanced Drive upgrade:

    python scripts/train_qz1_advanced_gridworld.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --device auto --optimizer muon5sym --episodes 1000 --resume

## Limits

This small grid task is only an initial action-feedback experiment. It does not establish general-world understanding. Muon5Sym is a reference optimizer; this experiment does not claim it outperforms AdamW. Replay only records experiences and calculates reverse returns/priorities; autonomous sleep scheduling and Fisher-weighted weight consolidation are not enabled. The runner does not perform broad English pretraining, conversation fine-tuning, speech recognition, image caption training, or final five-symbol QAT.


## Replay, terminal boundaries and Fisher/Q5 consolidation

Every transition now records `terminal=true` for either goal termination or time-limit truncation. Reverse lambda returns stop at that boundary and do not bootstrap from the following episode. Replay state format v2 records terminal flags; the loader accepts legacy v1 records and treats their terminal flags as unknown/false.

After the GridWorld runner reports `training_is_complete: true`, run the separate consolidation job:

    python scripts/consolidate_qz1_advanced_replay.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --device auto --batch-size 32 --eval-episodes 30

It samples terminal-aware replay, computes log-policy gradients for the five-action head, applies a diagonal Fisher/shadow-residual update with five-symbol stochastic commits, and evaluates the candidate on the exact same deterministic held-out seeds as the unmodified head. If mean reward or success rate regresses past its tolerance, parameters are restored and status becomes `rejected`; the promoter refuses rejected candidates.

An accepted candidate can be promoted into the active Drive model with:

    python scripts/promote_qz1_advanced_checkpoint.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --stage replay

The full model package is backed up before promotion. The trainer and simulator remain outside the immutable model package.


### GPU-only neural updates

GridWorld neural forward/backward and optimizer updates require CUDA. The Python simulator, dataset processing, replay hashing and checkpoint/package operations remain CPU-side. `--device auto` selects CUDA only; it fails explicitly when CUDA is unavailable. CPU training fallback is intentionally disabled.