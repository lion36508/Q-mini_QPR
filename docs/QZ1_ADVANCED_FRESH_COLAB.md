# QZ1 Advanced Fresh Model — Google Colab + Drive

## Purpose and isolation

This workflow creates a **new** QZ1 Advanced Brain v2 package in a separate Google Drive root:

- Model: `MyDrive/QZ1-Advanced-Fresh-Model/model/QZ1-Advanced-40M-Model`
- Training workspace: `MyDrive/QZ1-Advanced-Fresh-Model/training/QZ1-Advanced-Training`
- Raw source datasets: `MyDrive/QZ1-Advanced-Fresh-Model/datasets/`

It does not modify the existing `QZ1-40M`, Q-Mini light, or 5B folders. The model package is immutable during training; optimizer state, checkpoints, dataset manifests and reports live in the separate training workspace.

## Model size and status

The base Brain+Memory model has 39,989,240 parameters. The Advanced wrapper adds trainable memory/planning and sensor-adapter parameters; read the final measured parameter count from `advanced_config.json` and the package manifest (the current build is about 44.2M parameters). Do not call it an exactly-40M total model.

The package begins with initialized weights and status `initialized_not_trained`. The CPU generation smoke test checks code paths only; it does not demonstrate useful language ability. Image/audio adapters are initialized, not pretrained perception systems.

## Actual QZ1 token units

The language tokenizer has 272 IDs: ordinary UTF-8 bytes 0–255 plus 16 structural/control IDs. **One UTF-8 byte is one model token**. This is not BPE, so a 3.5–4 bytes/BPE-token conversion does not apply.

Stage-0 data reports the unique size of its approved `train.bin` byte stream separately from the training byte-token exposures. The trainer samples random windows with replacement, so:

```text
training_byte_tokens_seen = optimizer_steps × batch_size × sequence_length
```

This exposure count may revisit the same bytes. It is not the number of unique bytes in the corpus. For the pilot defaults (100,000 steps, batch 4, sequence length 512), the total is 204,800,000 byte-token exposures. The trainer now logs `training_byte_tokens_seen`, `pretraining_train_corpus_bytes`, `pretraining_token_unit=utf8_byte`, and `byte_tokens_seen_per_parameter`.

The often-quoted ~20 tokens per parameter is only an empirical compute-optimal planning heuristic from Chinchilla's Transformer experiments, not a universal minimum or QZ1 performance guarantee. See [QZ1 byte-level training strategy](QZ1_BYTE_LEVEL_TRAINING_STRATEGY.md) for the limitations and calculations. Do not infer an intelligence percentage, spelling percentage or chat score from token counts.

## Data choices

Choose one approved pair for each stage. Every training dataset must have a separate train and validation split with source, license, immutable revision and file hashes.

### Stage 0 — raw English text

You can supply your own legally usable UTF-8 `.txt` files under separate train and validation folders and use `scripts/prepare_qz1_english_pretraining.py`, or run the optional pinned TinyStories importer:

```bash
python scripts/import_tinystories_english.py \
  --training-dir /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/training/QZ1-Advanced-Training \
  --dataset-dir /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/datasets/tinystories
```

TinyStories is a narrow synthetic short-story corpus, not a human casual-chat dataset. Its published paper's token count uses its own tokenizer; do not copy that number into QZ1's raw-byte metric. The importer verifies the pinned source revision and SHA-256 values and emits raw UTF-8 byte streams. Its default status is `pending_review`. Inspect source/license/terms, file hashes and sample content before rerunning with `--approval APPROVE`. The approval flag is a reviewer assertion, not a license or safety check.

### Stage 1 — conversation fine-tuning

The optional OASST1 importer downloads a pinned English human-conversation subset, filters it according to its existing rules and leaves the manifest pending review. Alternatively, use your own reviewed casual-chat train/validation JSONL files. Each line is one conversation:

```json
{"messages":[
  {"role":"user","content":"Hi, how are you?"},
  {"role":"assistant","content":"I'm doing well, thanks. How are you?"}
]}
```

Place the files in Drive, for example:
- `MyDrive/QZ1-Advanced-Fresh-Model/datasets/conversations/train.jsonl`
- `MyDrive/QZ1-Advanced-Fresh-Model/datasets/conversations/validation.jsonl`

Then prepare them with the exact provenance details:

```bash
python scripts/prepare_qz1_conversation_data.py \
  --train-jsonl /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/datasets/conversations/train.jsonl \
  --validation-jsonl /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/datasets/conversations/validation.jsonl \
  --training-dir /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/training/QZ1-Advanced-Training \
  --source "Exact corpus name and source URL" \
  --license "Exact license identifier" \
  --revision "Immutable dataset revision"
```

Review the input/output samples, privacy/PII, rights, safety and data provenance; rerun the same command with `--approval APPROVE`. The second run rechecks exact hashes and approves the staged manifest without rewriting the JSONL files. The custom importer validates message schema, assistant supervision, duplicates and train/validation overlap, but does not automatically detect or remove PII or unsafe material.

**Use either OASST1 or the custom conversation importer in a training workspace, not both.** The current resolver intentionally requires exactly one JSONL file for each split; it refuses to silently mix datasets.

## Training stages and controls

- **Stage 0:** causal next-byte language-model pretraining on approved raw English byte streams.
- **Stage 1:** assistant-only next-token supervised fine-tuning on approved multi-turn conversation JSONL. User messages are context; assistant content is supervised.
- **Cognitive trace stage:** separate `scripts/train_qz1_advanced_cognitive_traces.py`, only after conversation training has been promoted. It verifies THINK/CALL_ALU/EMIT traces and trains controller/Exact ALU feedback heads. Ordinary language SFT by itself does not train or certify the Exact ALU, planner or tool controller.

The Stage-0 and Stage-1 pipeline records held-out validation metrics and resumable checkpoints in Drive and promotes completed best checkpoints after checks. The notebook default is a 100,000-step Stage-0 pilot and 5,000-step Stage-1 run; measure throughput, GPU memory and validation behavior before choosing a larger budget. Stage-0 uses random windows with replacement, so increasing steps increases exposure, not unique corpus size.

The last Colab cell is disabled by default (`RUN_GPU_TRAINING = False`). After both dataset manifests have been reviewed and approved, select a CUDA GPU runtime and explicitly enable it. CPU-only PyTorch can build/check the package but is not a practical full neural training target. The script explicitly requests CUDA; a CPU runtime will not silently start a long run. The current notebook does not enable TPU.

## Existing files and resume behavior

The builder creates/reuses only the fresh Drive paths above and verifies their integrity. Never delete a workspace to "fix" a training issue. If a run stops before completion, rerun the same training cell: the status/checkpoint hash, model hash, tokenizer fingerprint, dataset fingerprint, optimizer and precision are checked before resume. A completed/promoted stage is not silently retrained in place. Keep the source datasets and a backup of the Drive training workspace.

## References

- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), 2022.
- Eldan & Li, [TinyStories](https://arxiv.org/abs/2305.07759), 2023.
- [TinyStories dataset card](https://huggingface.co/datasets/roneneldan/TinyStories).


## Stage 2 — independently verified Exact-ALU/controller training

Stage 2 is separate from language training. It is only allowed after Stage 0 and Stage 1 have been promoted into the fresh Advanced package. The advanced trainer freezes the language/recurrent backbone by default and trains the controller and exact-number feedback encoder; full-backbone training is an explicit opt-in.

Prepare source JSONL files outside the workspace under `datasets/cognitive/`. Each line requires model-tokenized `input_ids`, optional `initial_registers`, and token-aligned `actions`. A `CALL_ALU` action includes `opcode`, `src1`, `src2`, `dst`, and an exact `expected_result`. Example:

```json
{"input_ids":[257,259,266,262,267,259,263,268,65],"initial_registers":[3,4],"actions":[{"position":2,"action":"THINK"},{"position":4,"action":"CALL_ALU","opcode":"ADD","src1":0,"src2":1,"dst":2,"expected_result":7},{"position":7,"action":"EMIT"}]}
```

Fractions use exact JSON objects such as `{"numerator":1,"denominator":3}`; floating-point numbers are rejected as exact targets. The importer independently runs each ALU event through both the QZ1 ExactScratchpad and a Python integer/Fraction oracle. Each `CALL_ALU` must be followed by at least one later token so the exact result can be teacher-forced and a future latent target exists. It rejects any wrong expected result, unsupported opcode, invalid register, duplicate trace or train/validation leakage. This verifies the labels before training; it does not guarantee the model always decides correctly at inference time.

First stage the traces (pending review):

```bash
python scripts/prepare_qz1_advanced_cognitive_data.py \
  --train-jsonl /path/to/cognitive-train.jsonl \
  --validation-jsonl /path/to/cognitive-validation.jsonl \
  --training-dir /path/to/QZ1-Advanced-Training \
  --source "Exact cognitive trace corpus name and URL" \
  --license "Exact license identifier" \
  --revision "Immutable trace dataset revision"
```

Inspect the source, license, sample data and manifest. Then rerun the exact command with `--approval APPROVE`. Stage-2 provenance is stored separately in `data/cognitive_dataset_manifest.json`, so it does not replace the Stage-1 conversation manifest.

After Stage-1 promotion, run the optional GPU trainer:

```bash
python scripts/train_qz1_advanced_cognitive_traces.py \
  --model-package /path/to/QZ1-Advanced-40M-Model \
  --training-dir /path/to/QZ1-Advanced-Training \
  --train-jsonl qz1-cognitive-train.jsonl \
  --validation-jsonl qz1-cognitive-validation.jsonl \
  --device cuda --precision auto --optimizer adamw --epochs 5 --max-steps 0 \
  --train-planner --planner-loss-weight 0.1
```

The example explicitly enables an optional self-supervised planner objective: each earlier trace segment's `plan_state` predicts the detached final hidden state of a later segment from the same verified trace. It reports `planner_prediction_loss` (SmoothL1) and cosine similarity separately from controller accuracy. This is latent future-state prediction, not a direct goal-completion or task-planning benchmark. The objective defaults off in the trainer unless `--train-planner` is supplied. Checkpoint resume fingerprints both the planner flag and loss weight. With planner training enabled, best-checkpoint selection combines held-out controller macro accuracy with the weighted planner prediction loss; the selected controller accuracy and planner loss are both retained in validation metadata. The promotion tool accepts a best checkpoint from an earlier step than the final/latest training checkpoint, while rejecting any checkpoint from a future step.

It writes its resumable checkpoints under `checkpoints/advanced/` and does not change the model package during training. Inspect `advanced_cognitive_status.json`, held-out controller accuracy, and planner prediction metrics. Only then promote the best checkpoint:

```bash
python scripts/promote_qz1_advanced_checkpoint.py \
  --model-package /path/to/QZ1-Advanced-40M-Model \
  --training-dir /path/to/QZ1-Advanced-Training \
  --stage cognitive
```

Promotion makes a backup and updates only the new Advanced package/workspace binding. Never treat a successful verifier/import as evidence that the neural controller has learned reliable tool selection; test held-out traces and real inference behavior separately.
