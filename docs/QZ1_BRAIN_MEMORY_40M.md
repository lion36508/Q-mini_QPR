# QZ1 Brain + Internal Memory — 40M

## Model / training separation

QZ1 has two one-way-separated components:

- **Model package (qz1)**: architecture, recurrent memory, tokenizer, initialization weights, immutable config, integrity checks and inference API.
- **Training package (qz1_training)**: PyTorch dataset ingestion, collators, trainer, AdamW, learning-rate schedule, optimizer checkpoints, validation and inference-weight exports. It imports the model package; the model package never imports the training package.

The model package contains no dataset, trainer code, optimizer state, training status, reports or training checkpoints. The training workspace is a separate directory. The trainer verifies the model package before use and does not write into it.

## CPU model architecture

The default model is exactly **39,989,240 unique parameters**, within the fixed 40M budget:
- vocabulary: 272 IDs (256 UTF-8 bytes and 16 structural IDs);
- model width: 512;
- 16 recurrent causal blocks;
- 8 memory heads per block;
- 32-wide key and value heads;
- SwiGLU hidden width: 1,268;
- tied token embedding and language output weights;
- attention-free recurrent Block-Cayley-Delta memory;
- THINK / CALL_ALU / EMIT and typed ALU controller heads, not enabled for autonomous dispatch in the chat wrapper.

The model initializer always constructs the model on CPU with deterministic seeding and restores the caller's RNG stream. The builder asserts that every model parameter is on CPU before writing the package. It does not invoke CUDA or TPU.

Storage estimates (excluding filesystem overhead):
- FP32 initial weights: 159,956,960 bytes, about 152.5 MiB;
- FP16/BF16 weight-only export: about 76.3 MiB (not currently the training format);
- estimated full AdamW training checkpoint: roughly 456 MiB before serialization overhead;
- recurrent fast state: 512 KiB per active conversation in FP32.

The recurrent state is runtime state, not a persistent learned parameter. Carry it between chunks/turns in one conversation and reset it between independent conversations.

## Step 1 — Build only the model on CPU

Install the optional PyTorch dependency and build the immutable model package:

    python -m pip install '.[torch]'
    python scripts/build_qz1_40m_package.py \
      --output ./artifacts/QZ1-40M-Model

The resulting directory and ZIP contain:
- initial_checkpoint.pt — deterministic step-zero FP32 weights, marked trained=false;
- model_config.json — exact model architecture and measured parameter count;
- tokenizer.json — the fixed UTF-8 byte tokenizer;
- MODEL_CARD.md, manifest.json, SHA256SUMS;
- source_snapshot/ — model/runtime source only.

No training data or training scripts are embedded in the model artifact. The model package is immutable after creation.

## Step 2 — Create a separate CPU/PyTorch training workspace

Install the training extra from the repository root (it uses PyTorch, not a second framework):

    python -m pip install '.[training,data-import]'

Then initialize a workspace bound to the model package:

    python scripts/init_qz1_40m_training_workspace.py \
      --model-package ./artifacts/QZ1-40M-Model \
      --output ./artifacts/QZ1-40M-Training

This creates a separate directory containing:
- data/dataset_manifest.json — initially empty and not approved;
- training_config.json — CPU, FP32, batch/chunk, optimizer and scheduler defaults;
- README.md — data admission instructions.

### Optional: import real English human conversations

For a quick English-only starting corpus, the importer supports the official [OpenAssistant OASST1 dataset](https://huggingface.co/datasets/OpenAssistant/oasst1), listed as Apache-2.0 and described by its publisher as human-generated, human-annotated conversation trees. It includes multiple languages; the importer keeps English only (lang=en). It filters to English, human (synthetic=false), non-deleted, reviewed and ready-for-export rows; requires zero values for spam, failed-task, language-mismatch, PII, inappropriate, hate-speech, sexual-content, toxicity and violence labels; applies conservative thresholds to Detoxify toxicity/threat/identity/sexual-explicit scores; keeps only best-ranked assistant replies; and removes duplicates and overlong paths.

    python scripts/import_oasst1_english.py \
      --training-dir ./artifacts/QZ1-40M-Training \
      --approve

The importer resolves the requested Hugging Face revision to an exact commit SHA, reconstructs complete alternating user/assistant paths, keeps the source train/validation tree splits separate, removes normalized duplicates and overlong examples, and records the source revision, Apache-2.0 license, hashes and filtering report in the training workspace. The --approve flag marks the filtered files approved for Stage 1; inspect oasst1_import_report.json and the resulting conversations before using it. Without --approve, the manifest remains pending and training refuses to start. This is a starting conversational corpus, not a substitute for broader domain-specific coverage or independent evaluation.

Place real, legally usable English conversation files inside the workspace's data/ folder. The JSONL format is one conversation per line:

    {"messages":[
      {"role":"user","content":"Hi"},
      {"role":"assistant","content":"Hello."}
    ]}

Training requires two different files, one with split=train and one with split=validation. Each manifest entry must contain the actual source, license, version, split and lowercase SHA-256. Set manifest status to approved only after confirming the license, provenance, privacy requirements, deduplication and train/validation separation. No fake or placeholder conversation corpus is supplied by the repository.

To calculate a real file hash:

    import hashlib
    from pathlib import Path

    def sha256(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

Then add the returned hashes and real provenance fields to training workspace data/dataset_manifest.json. The training program refuses unapproved manifests, missing provenance, hash mismatches, duplicated conversations and train/validation overlap.

## Recommended: review-gated one-command CPU workflow

The launcher below builds the model package only when it is missing, reuses an
existing model/workspace without overwriting them, and forces CPU-only FP32
training. It keeps the immutable model package separate from all mutable
training files.

First, import the official English OASST1 corpus. This step **does not start
training** and leaves the data pending review:

    python scripts/run_qz1_40m_cpu_stage1.py \
      --model-package ./artifacts/QZ1-40M-Model \
      --training-dir ./artifacts/QZ1-40M-Training \
      --import-oasst1

Review `oasst1_import_report.json`, `data/oasst1-en-train.jsonl`, and
`data/oasst1-en-validation.jsonl` for language, filtering, provenance,
privacy, and content before approving. The report pins the exact OASST1
dataset commit and records Apache-2.0 provenance and file hashes.

After review, explicitly approve and begin or resume Stage-1 training:

    python scripts/run_qz1_40m_cpu_stage1.py \
      --model-package ./artifacts/QZ1-40M-Model \
      --training-dir ./artifacts/QZ1-40M-Training \
      --approve-oasst1

A one-step smoke test can be run by adding `--max-steps 1 --save-every 1`.
It is only a software/checkpoint smoke test, not meaningful model training.
Then rerun the same command **without** `--max-steps` to continue from the
authenticated checkpoint. Use the same epoch/config settings when resuming.
The launcher sets `CUDA_VISIBLE_DEVICES=""`, validates dataset hashes and
workspace/model identity, and checks the immutable model package again after
training. It never deletes existing checkpoints or silently reinitializes a
workspace. The first import and approval are intentionally separate commands
so the corpus is reviewed before it can be used.

The 40M recurrent model may train slowly on CPU. This launcher prepares and
starts training on the machine where it is run; it does not run a background
training job or provide a pre-trained checkpoint by itself.

## Step 3 — CPU-only Stage-1 training

    python scripts/train_qz1_40m_conversations.py \
      --model-package ./artifacts/QZ1-40M-Model \
      --training-dir ./artifacts/QZ1-40M-Training \
      --train-jsonl train.jsonl \
      --validation-jsonl validation.jsonl \
      --max-steps 1 --save-every 1

This one-step run is a smoke test, not meaningful training or a validation result. After it succeeds, rerun the same command without max-steps to continue the configured epochs. The workspace records exact model-manifest, tokenizer and dataset fingerprints, optimizer step, scheduler configuration and data cursor. A resumed run rejects changed model/data/config identities instead of silently continuing with incompatible state.

The CLI is CPU-only and uses PyTorch FP32. Thread count and other defaults come from the separate training_config.json and can be overridden with explicit command-line options. The recurrent core processes tokens sequentially; CPU throughput must be measured on the actual machine. A 40M parameter model can be slow to train on CPU, so begin with a small validated corpus, inspect loss/validation and resource use, and scale only after a successful smoke test.

## Separate training outputs

All mutable outputs are written under QZ1-40M-Training, never into QZ1-40M-Model:

- checkpoints/latest_checkpoint.pt — model, optimizer, scheduler, RNG and exact data cursor for resume;
- checkpoints/best_validation_checkpoint.pt — best training checkpoint, when validation has completed;
- checkpoints/latest_model_weights.pt and best_model_weights.pt — safe, weights-only PyTorch inference exports;
- reports/validation.jsonl — held-out loss/perplexity by epoch;
- training_status.json — SHA-256 identities, cursor, current/best checkpoint and validation metadata.

The chat loader consumes only the weights-only model export. It does not load optimizer/RNG checkpoint payloads. The training-side selector verifies the exported weights against the separate status file and model-package identity before giving them to the model loader.

## CPU chat

    python scripts/chat_qz1_40m.py \
      --model-package ./artifacts/QZ1-40M-Model \
      --training-dir ./artifacts/QZ1-40M-Training \
      --session-state ./artifacts/QZ1-user-session.pt

The CLI selects the best validated inference weights. It refuses unvalidated weights unless --allow-unvalidated is explicitly supplied for debugging. Step-zero random weights are blocked unless --allow-untrained is used for an interface smoke test. The session file stores only this conversation's recurrent memory; it must be kept outside both model and training directories and must not be shared between conversations/users.

## Stage 2 — exact supervised cognitive traces

Stage-2 utilities are in the separate `qz1_training` package:

- `verify_cognitive_trace_record` rejects unaligned labels, unsupported commands, uninitialized registers and resource violations.
- Every ALU event is executed by `ExactScratchpad` and cross-checked against an independent Python `int`/`Fraction` oracle. The declared expected result must match both.
- `QZ1CognitiveTraceTrainer` freezes the language backbone by default, trains THINK/CALL_ALU/EMIT and typed ALU register/opcode heads, and trains the exact-number feedback encoder.
- For each verified CALL_ALU event, the exact oracle result is injected into recurrent memory immediately after that action token and before the next token (teacher forcing).
- Stage-2 checkpoints bind model configuration, tokenizer fingerprint, dataset fingerprint, optimizer state and trace cursor.

The trace JSONL contains pre-tokenized IDs plus explicit position-aligned targets. Example:

    {
      "input_ids": [257, 259, 262, 65, 66],
      "language_labels": [-100, -100, -100, 65, 66],
      "initial_registers": [2, 3],
      "actions": [
        {"position": 2, "action": "CALL_ALU", "opcode": "ADD",
         "src1": 0, "src2": 1, "dst": 2, "expected_result": 5},
        {"position": 4, "action": "EMIT"}
      ]
    }

The trace labels must be generated and curated independently; plain chat text is not automatically converted into trusted cognitive labels. Boolean ALU feedback is verified by the trace reader but the present exact-number encoder does not yet encode boolean values, so the Stage-2 memory-injection trainer rejects those traces.

Add the two trace files to the existing approved `data/dataset_manifest.json` using the split names `cognitive_train` and `cognitive_validation`, each with its real source, license, version and SHA-256. Then run:

    python scripts/train_qz1_40m_cognitive_traces.py \
      --model-package ./artifacts/QZ1-40M-Model \
      --training-dir ./artifacts/QZ1-40M-Training \
      --train-jsonl cognitive-train.jsonl \
      --validation-jsonl cognitive-validation.jsonl \
      --max-steps 1 --save-every 1

Stage 2 refuses to start until Stage 1 has a best held-out-validated checkpoint. Its optimizer checkpoint, reports and inference-only weights are saved under `QZ1-40M-Training/stage2/`. Resume is fingerprint-checked. The default freezes the language backbone and trains only the controller and exact-number feedback encoder; set `--train-backbone` to opt into language-core updates and a non-zero `--language-loss-weight`.

## Stage 3 — bounded verifier-backed rejection sampling

`bounded_verified_rejection_sample` accepts 4–8 candidate trajectories from a caller-supplied generator. It enforces explicit THINK/ALU-call budgets, rejects malformed or duplicate candidates, and retains only candidates accepted by a separate verifier. It chooses among accepted candidates by declared compute cost, not model confidence.

The current integrated chat generator emits ordinary text, not full candidate action traces. Therefore this is a verified sampling utility for a trace-producing generator; end-to-end generation of candidate cognitive trajectories and calibration/accuracy-versus-compute evaluation remain outstanding.

## Stage 4 — CPU anchored Fisher replay consolidation

`QZ1SleepConsolidator` provides an explicit offline update for the integrated 40M model. It requires non-empty, distinct replay and anchor conversation sets; rejects overlapping prompt fingerprints; measures held-out anchor loss; accumulates a diagonal Fisher estimate from replay gradients; applies a bounded CPU update; and rolls back model/Fisher/anchor state when the same anchor protocol regresses beyond tolerance or evaluation fails.

This is a caller-invoked consolidation operation, not an automatic wake/sleep scheduler. It does not synthesize trusted rewards or replay data. The separate Phase-1 `PlasticityHook` remains a distinct API for the non-verbal `qmini` Brain.

Add separate `sleep_replay` and `sleep_anchor` entries to the approved workspace dataset manifest, with source/license/version/SHA-256 metadata, then run:

    python scripts/consolidate_qz1_40m_sleep.py \
      --model-package ./artifacts/QZ1-40M-Model \
      --training-dir ./artifacts/QZ1-40M-Training \
      --replay-jsonl sleep-replay.jsonl \
      --anchor-jsonl sleep-anchor.jsonl

Sleep state, reports and any accepted consolidated weights are kept in `QZ1-40M-Training/stage4/`. Re-running requires the same model, dataset and checkpoint fingerprints.

## What is and is not complete

Implemented as code and tested on CPU:
- deterministic CPU/FP32 model builder with exact 39,989,240 parameter guard;
- immutable model package and one-way separated PyTorch training package/workspace;
- Stage-1 assistant-only next-token training, chunked TBPTT, recurrent state carry, padding/reset guards, validation, strict resume and weights-only inference exports;
- Stage-2 exact ALU trace verifier, controller/number-encoder trainer, teacher-forced exact feedback and strict-resume trace checkpoints;
- Stage-3 bounded rejection-sampling gate requiring an external verifier;
- Stage-4 explicit CPU Fisher replay consolidation with disjoint anchors and full rollback.

Not yet complete or proven:
- no approved English training corpus has been supplied, and no actual Stage-1 or Stage-2 training run has completed;
- Stage 2 currently rejects boolean result injection and has no curated, split-by-problem-template trace corpus;
- Stage 3 is not yet connected to a model-native structured trajectory generator; broad logic verifiers and calibration/evaluation curves are absent;
- Stage 4 requires caller-supplied replay/anchor sets and is not an automatic online wake-to-sleep service;
- no demonstrated assistant quality, ARM/mobile inference kernel, or measured training/inference throughput is available.

Green tests verify code contracts, not model intelligence. The initial 40M weights remain random until a real licensed English corpus is approved and training completes.

## AI-specific cognitive runtime

The optional event-triggered AI runtime adds user-controlled episodic memory, correction capture and conditional task goals without changing the 40M architecture or checkpoint format. It is activated by the new CPU chat command, and stores its hash-chained memory file outside the immutable model and training workspace. See [QZ1 AI Cognitive Runtime](QZ1_COGNITIVE_RUNTIME.md).

This does not make the model conscious or update its neural weights during chat. User corrections are retained as unverified/user-confirmed context. Any later weight update must go through reviewed data admission, offline CPU training and held-out evaluation.
