# QZ1 Advanced Fresh Model — Google Colab + Drive

## Purpose

This workflow creates a **new** QZ1 Advanced Brain v2 package in a separate Google Drive root:

- Model: `MyDrive/QZ1-Advanced-Fresh-Model/model/QZ1-Advanced-40M-Model`
- Training workspace: `MyDrive/QZ1-Advanced-Fresh-Model/training/QZ1-Advanced-Training`

It does not modify the existing `QZ1-40M`, Q-Mini light, or 5B folders.

## What the build cell does

1. Mounts Google Drive.
2. Checks out the exact source commit `c03d3886188377dd35f44c32ad92f4761d103d8b`.
3. Installs the local package without replacing Colab's installed CUDA-enabled PyTorch.
4. Runs focused Advanced Brain / generation / pipeline tests.
5. Builds the base Brain+Memory package on CPU if absent.
6. Initializes a separate training workspace if absent.
7. Integrates the Advanced Brain v2 wrapper, verifies package hashes and workspace binding, and runs a CPU generation smoke test.

The advanced model contains causal byte-patch features, sparse-bank delta memory, multi-pole memory, Hopfield episodic retrieval, ACC-style conflict monitoring, and bounded latent planning. The image/audio encoders are initialized adapters; they are **not pretrained perception systems**.

## Model size and training status

The base Brain+Memory package has 39,989,240 parameters. The Advanced wrapper adds trainable components, so the final count is read from `advanced_config.json` rather than incorrectly described as a 40M-total model.

The package is created with initialized weights and status `initialized_not_trained`. No pretrained or trained weights are supplied. The CPU smoke test validates code and generation paths only; it does not demonstrate useful language ability.

## Data and training

- OASST1 import cell downloads the publisher's dataset at a pinned revision and applies the repository's English / reviewed / non-synthetic / safety filtering. It creates a `pending_review` manifest by default.
- For raw-text Stage 0, put licensed UTF-8 `.txt` files in separate train and validation Drive folders, then call `scripts/prepare_qz1_english_pretraining.py` with exact source, license and revision strings. Its default manifest is pending review.
- Manually inspect provenance, licenses, sample content, hashes and train/validation separation. Only then use the explicit approval flag.
- The last Colab cell starts/resumes Stage 0 and Stage 1 only after both manifests are approved. It requires CUDA, records checkpoints/reports in the separate Drive workspace and promotes checkpoints only after held-out validation.

The default targets (100,000 pretraining steps and 5,000 conversation steps) are substantial. Edit them only after measuring the first runs. Colab may disconnect; repeat the same cell to resume authenticated checkpoints. Keep a copy of original data and ensure that its license permits this use.

## Colab limits

Select **Runtime → Change runtime type → GPU** before training. Colab does not guarantee a specific GPU model or uninterrupted session availability. TPU is not enabled in this project workflow.


## Exact data preparation commands

Stage 0 input folders:

- `MyDrive/QZ1-Advanced-Fresh-Model/datasets/pretraining/train/`
- `MyDrive/QZ1-Advanced-Fresh-Model/datasets/pretraining/validation/`

First create a pending manifest:

```bash
python scripts/prepare_qz1_english_pretraining.py \
  --train-dir /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/datasets/pretraining/train \
  --validation-dir /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/datasets/pretraining/validation \
  --output-dir /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/training/QZ1-Advanced-Training/data/english_pretraining \
  --source "Exact dataset name and URL" \
  --license "Exact license identifier" \
  --revision "Exact immutable dataset revision"
```

Only after verifying the exact source/license, source files, hashes and disjoint splits, rerun with `--approval APPROVE`.

The OASST1 import cell resolves the dataset revision to an immutable commit and deliberately leaves it pending. Review `oasst1_import_report.json` and sample JSONL records, then approve that exact revision:

```bash
python scripts/import_oasst1_english.py \
  --training-dir /content/drive/MyDrive/QZ1-Advanced-Fresh-Model/training/QZ1-Advanced-Training \
  --revision "EXACT_COMMIT_FROM_oasst1_import_report.json" \
  --approve --overwrite
```

Do not approve a corpus whose license, provenance, privacy or content you have not checked.
