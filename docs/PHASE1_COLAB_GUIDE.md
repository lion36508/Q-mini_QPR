# QZ1 Phase-1 Colab guide — one-cell edition

Open the single-cell notebook:

https://colab.research.google.com/github/lion36508/Q-mini_QPR/blob/feat/phase1-brain-colab-drive-training/colab/QZ1-Phase1-Standalone-Brain-Experience-Learning.ipynb

Run the one Python cell from top to bottom. The cell itself:
1. Mounts Google Drive.
2. Checks out a pinned source revision.
3. Installs the project training extra.
4. Adds the repository src directory directly to sys.path and checks that qmini resolves to the expected package. This prevents the prior ModuleNotFoundError caused by a missing install/path or a restarted notebook kernel.
5. Runs the standalone Brain tests and a temporary in-memory smoke test.
6. Looks for genuine train/validation data and only starts learning when both exist.
7. Saves epoch checkpoints, optimizer state and best-validation weights in Drive.

## Required Drive files

- MyDrive/QZ1-Brain-Phase1/data/train.npz
- MyDrive/QZ1-Brain-Phase1/data/validation.npz

Both files require:
- obs: float32 [episodes, time, observation_features]
- prev_action: float32 [episodes, time, action_features]
- vitals: float32 [episodes, time, vitals_features]

Optional:
- alu_feedback: float32 [episodes, time, alu_features]
- episode_reset: bool [episodes, time]
- valid_mask: bool [episodes, time]

Each row is one independent episode. For variable-length episodes, right-pad and set valid_mask=False at the padded tail. Validation episodes must be held out from training. Inputs must be consistently scaled, numeric and finite.

## What is trained

The Phase-1 Brain learns next-observation and next-vitals prediction using a shifted, masked self-supervised loss. It does not learn useful motor actions or ALU commands from this loss alone. Environment adapters, action execution and later language training remain outside this package.

## Drive output

MyDrive/QZ1-Brain-Phase1/runs/baseline-v1/

The latest checkpoint includes model and optimizer state. Resume is rejected when source revision, Brain configuration or dataset hashes differ. A temporary random smoke test is never written as a trained checkpoint.

No pretrained or trained model is supplied by this notebook; actual predictive learning requires genuine experience data and held-out validation.
