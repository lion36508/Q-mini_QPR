# QZ1 Phase-1 Colab guide

This notebook trains only the standalone, non-verbal QZ1 Brain. It does not include an Environment, simulator, reward function, task logic, tokenizer, language-model head or Language Bridge.

## Open in Colab

https://colab.research.google.com/github/lion36508/Q-mini_QPR/blob/feat/phase1-brain-colab-drive-training/colab/QZ1-Phase1-Standalone-Brain-Experience-Learning.ipynb

## Drive layout

Create the following files after collecting and reviewing real experience data:

- MyDrive/QZ1-Brain-Phase1/data/train.npz
- MyDrive/QZ1-Brain-Phase1/data/validation.npz

Each file must contain:
- obs: float32 [episodes, time, observation_features]
- prev_action: float32 [episodes, time, action_features]
- vitals: float32 [episodes, time, vitals_features]
- optional alu_feedback: float32 [episodes, time, alu_features]
- optional episode_reset: bool [episodes, time]
- optional valid_mask: bool [episodes, time]

Each first-axis row is one independent episode. Use a separate held-out validation set. If examples have different lengths, pad them to a common sequence length and set padding positions to false in valid_mask. The notebook forces episode_reset at t=0 for each row.

The sensor producer/adapter is intentionally not part of the Brain. It must map real observations, previous actions and vitals to stable, consistently scaled numeric features. Values must be finite. Remove personal/sensitive information unless the data is explicitly authorized for this use.

## Learning objective

The built-in Phase-1 trainer predicts the next observation and next vitals from the current sensory sequence. It uses shifted temporal targets, masks padding and episode boundaries, checks finite gradients, clips gradients, and applies AdamW.

Predictive loss updates the shared representation and predictive heads. It does not supervise useful motor choices, the THINK/CALL_ALU/EMIT policy, or ALU command fields. Those require a distinct approved trace source and objective.

## Storage and resume

Model/training outputs are kept under:

MyDrive/QZ1-Brain-Phase1/runs/baseline-v1/

The model is initialized on CPU and trained on CUDA when available; otherwise the notebook falls back to CPU. The latest checkpoint contains optimizer state and strict identities for source revision, configuration and data hashes. It rejects a resume if any identity changes. Use a new run folder when changing dimensions or architecture.

A random-input smoke test is included only to verify code paths. It is never saved or used as the training corpus.

## Current status caveat

A successful notebook setup, unit-test run, or smoke test does not mean the Brain has learned. A trained predictive checkpoint exists only after real data has been supplied and training plus held-out validation has completed.
