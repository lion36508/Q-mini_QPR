# QZ1 Brain + Internal Memory — 40M

## Status and exact scope

This is the first integrated 40M-parameter model package target for QZ1.

Included in the model:
- one attention-free causal recurrent language backbone;
- per-layer trainable Block-Cayley-Delta memory projections and update gates;
- a tied-token-embedding language head;
- THINK / CALL_ALU / EMIT and typed ALU-command controller heads;
- a learned exact-number feature encoder.

Not included:
- simulator, Gym, game, robot or task environment;
- environment-specific observations, rewards, policies or task rules;
- external teacher model or teacher weights;
- synthetic or placeholder conversation data;
- claims of completed training or assistant intelligence.

The Brain and its memory modules are one nn.Module and share one model checkpoint. The fast recurrent values are explicit runtime state returned by the model. They are not permanent learned parameters: carry them between chunks or turns in one conversation, and reset them between independent conversations. A future Environment adapter can connect to the model's typed interface without being packaged into the Brain.

## 40M architecture

The default configuration is:
- vocabulary: 272 IDs (256 UTF-8 byte values and 16 structural IDs);
- model width: 512;
- recurrent blocks: 16;
- memory heads per block: 8;
- key/value width per head: 32/32;
- SwiGLU hidden width per block: 1,268;
- tied token embedding/output matrix;
- power-law memory branch disabled in the first baseline;
- optional topological/contact Environment extensions disabled.

QZ1BrainMemory40M measures the actual instantiated parameter count and rejects a configuration outside 39,900,000–40,100,000. The default architecture is pinned to exactly 39,989,240 unique parameters (the token embedding and output projection are tied and counted once). CI checks that exact instantiated count, rather than trusting a handwritten estimate.

Storage estimates, excluding filesystem/container overhead:
- FP32 initial weights: 159,956,960 bytes (about 152.5 MiB).
- BF16/FP16 weight-only export: about 76.3 MiB; this is not the format used by the CPU builder.
- Stage-1 AdamW optimizer state is created only when training begins. Its two FP32 moment tensors cover the trainable causal backbone; a full training checkpoint is therefore roughly 456 MiB before serialization overhead.
- Fast recurrent state: 512 KiB per active conversation at FP32, independent of the number of generated tokens.

The recurrent fast-state tensor size for one active conversation is 16 x 8 x 32 x 32 float32 values, or 524,288 bytes (512 KiB), excluding temporary activations. This state is external to the persistent weight checkpoint and must be managed per conversation/session.

## Tokenizer and conversation format

ByteConversationTokenizer is deterministic and initialized without a corpus. UTF-8 bytes map to IDs 0–255; IDs 256–271 are explicit structural tokens. This avoids a random/untrained BPE vocabulary in the initial model package and supports English, Hinglish and other UTF-8 scripts at byte level. It is not as sequence-efficient as a learned BPE tokenizer; that is an explicit trade-off for a stable, corpus-independent initial package.

Conversation JSONL uses one record per conversation:

    {"messages":[
      {"role":"user","content":"Hi"},
      {"role":"assistant","content":"Hello."}
    ]}

By default, user/system/developer/tool content is context and assistant role/content/message-end tokens are supervised. The EOS marker is supervised when the conversation ends with an assistant message. Dataset manifests must record the source, license, version, split and SHA-256. No dataset is bundled until a real licensed corpus is supplied. The training entry point refuses to run unless the manifest status is approved and the dataset file hash matches exactly.

## CPU package builder

From a checked-out repository with the optional PyTorch dependency installed:

    python -m pip install '.[torch]'
    python scripts/build_qz1_40m_package.py \
      --output ./artifacts/QZ1-40M-Model

The builder initializes the complete model on CPU with a deterministic seed and creates:
- initial_checkpoint.pt — step-zero FP32 initial weights, explicitly marked trained: false;
- model_config.json — exact architecture fields and parameter count;
- tokenizer.json — complete fixed vocabulary and special-token mapping;
- training_config.json — initial language-training defaults;
- data/dataset_manifest.json — empty until an approved corpus is supplied;
- source_snapshot/ — tracked repository source, tests, docs and scripts;
- MODEL_CARD.md, manifest.json, SHA256SUMS;
- a ZIP archive alongside the package directory.

The package is self-contained for source and model initialization, but it does not contain a licensed conversation corpus or learned weights. Its initialized checkpoint must not be presented as a trained assistant. The builder checks the parameter count before writing and uses temporary output before replacing the destination. The root manifest and release checksum file cover immutable code/config/tokenizer/initial-weight files; data/dataset_manifest.json is intentionally mutable so approved corpus provenance can be added later. Training data files are checked against their own manifest SHA-256 and license/provenance fields before they are read.

### Google Colab / Drive

Run these commands in a Colab notebook cell (Drive mounting belongs in the notebook kernel, not in a subprocess):

    from google.colab import drive
    drive.mount("/content/drive")

    !git clone --depth 1 --branch feat/qz1-40m-brain-memory-package \
      https://github.com/lion36508/Q-mini_QPR.git
    %cd Q-mini_QPR

    import torch
    print("CPU builder PyTorch:", torch.__version__)
    assert torch.cuda.is_available() is False  # this build step is CPU-only

    !python scripts/build_qz1_40m_package.py \
      --output /content/drive/MyDrive/QZ1-40M-Model

This writes both the folder and QZ1-40M-Model.zip into Google Drive. Colab already includes PyTorch in its standard notebook runtimes; do not reinstall or replace the accelerator's PyTorch stack merely to build the CPU package. If PyTorch is genuinely missing in a non-Colab environment, install the repository's optional torch extra there. The builder explicitly creates model tensors on CPU even when the Colab runtime has TPU selected. The TPU is reserved for a later training run. The free Colab tier does not guarantee that a TPU is available for every session, and runtime lifetime/usage limits are dynamic. Save periodic checkpoints to Drive and treat a TPU run as interruptible. The initial model package can still be built on CPU if no TPU is offered.

## Stage-1 conversation training

QZ1ConversationTrainer implements a first language-training path:
- assistant-only next-token cross entropy;
- batches with right padding and explicit attention masks;
- fixed-size chronological chunks (128 tokens by default);
- recurrent memory passed between chunks;
- TBPTT detach at each chunk boundary;
- cross-chunk next-token supervision counted exactly once;
- rows whose right-padded conversations have ended are removed from later chunks, preventing all-padding rows from entering the recurrent model;
- AdamW with linear warm-up and cosine decay to a configurable learning-rate floor, gradient clipping, atomic checkpoint writes, model/tokenizer/data fingerprints and strict resume checks. The planned total optimizer-step count, warm-up and schedule floor are part of the checkpoint fingerprint.

Example:

    import torch
    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.conversation_tokenizer import ByteConversationTokenizer
    from qz1.conversation_training import (
        QZ1ConversationTrainer, ConversationTrainerConfig
    )

    tokenizer = ByteConversationTokenizer()
    model = QZ1BrainMemory40M()
    trainer = QZ1ConversationTrainer(
        model,
        tokenizer_fingerprint=tokenizer.fingerprint,
        dataset_fingerprint="<sha256-of-approved-training-split>",
        config=ConversationTrainerConfig(chunk_size=128),
        device="cpu",  # use device="tpu" only after TorchTPU probe passes
    )

For the Colab TPU runtime, install the compatible CPU PyTorch wheel and the current native TorchTPU package using the installation command from the current PyTorch TPU guide:

    !python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    !python -m pip install torch_tpu

After installation, restart the runtime if Colab requests it. Current PyTorch documentation uses torch_tpu and device type "tpu"; new runs should not start with the deprecated PyTorch/XLA backend. Verify the runtime before moving the model:

    import torch
    import torch_tpu  # registers the native TPU device backend
    print("Torch:", torch.__version__)
    print("TPU tensor device:", torch.randn(2, 2, device="tpu").device)
    assert torch.randn(2, 2, device="tpu").device.type == "tpu"
    model = model.to("tpu")
    trainer = QZ1ConversationTrainer(..., device="tpu")

Before the first training run, add the licensed JSONL file to PACKAGE/data and register it in data/dataset_manifest.json. Example manifest entry (replace every value with the actual provenance and SHA-256):

    {
      "format": "qz1-dataset-manifest-v1",
      "status": "approved",
      "datasets": [
        {
          "file": "train.jsonl",
          "source": "publisher or dataset URL",
          "license": "actual license identifier",
          "version": "dataset release/version",
          "split": "train",
          "sha256": "SHA-256 of train.jsonl"
        },
        {
          "file": "validation.jsonl",
          "source": "publisher or dataset URL",
          "license": "actual license identifier",
          "version": "dataset release/version",
          "split": "validation",
          "sha256": "SHA-256 of validation.jsonl"
        }
      ]
    }

Run a one-step smoke test before a longer TPU run:

    !python scripts/train_qz1_40m_conversations.py \
      --package /content/drive/MyDrive/QZ1-40M-Model \
      --train-jsonl train.jsonl \
      --validation-jsonl validation.jsonl \
      --device tpu --max-steps 1 --save-every 1

After that run succeeds and the checkpoint is saved, resume without --max-steps:

    !python scripts/train_qz1_40m_conversations.py \
      --package /content/drive/MyDrive/QZ1-40M-Model \
      --train-jsonl train.jsonl \
      --validation-jsonl validation.jsonl \
      --device tpu --epochs 1 --save-every 25

The script records its epoch/batch cursor, checks dataset SHA-256 and license provenance fields, and resumes the optimizer and model state from checkpoints/latest_checkpoint.pt. It derives total optimizer steps from the approved training split, batch size and epoch count, then applies linear warm-up followed by cosine decay. The warm-up and learning-rate floor can be set with --warmup-steps and --min-learning-rate-ratio; these values are checkpoint-fingerprinted and must remain unchanged for resume. It writes checkpoints to Drive so a terminated Colab runtime can be resumed. Accelerator RNG is not captured, so this is state/data-cursor resume, not a guarantee of bitwise-identical stochastic replay.

TorchTPU is the current native PyTorch TPU backend. It registers device type "tpu" and uses ordinary PyTorch optimizer semantics; PyTorch/XLA is deprecated for new workloads. The device="tpu" route still requires a real TPU smoke test, a short forward/backward/update test, and a checkpoint round trip before a long run. The recurrent implementation is sequential across tokens; throughput and compile/eager behavior must be measured rather than assumed. Start with FP32 parameters and the backend's documented float32 matmul precision. Mixed precision can be enabled only after numeric parity and memory tests.

## Chat inference and memory continuation

The qz1.generation_40m.QZ1BrainMemoryGenerator wrapper formats chat prompts and returns both generated text and a versioned QZ1BrainMemoryState.

Fresh conversation (the prompt may contain the full available history):

    from qz1.brain_memory_40m import QZ1BrainMemory40M
    from qz1.conversation_tokenizer import ByteConversationTokenizer
    from qz1.generation_40m import QZ1BrainMemoryGenerator

    model = QZ1BrainMemory40M()
    tokenizer = ByteConversationTokenizer()
    chat = QZ1BrainMemoryGenerator(model, tokenizer)

    reply = chat.generate_reply(
        [
            {"role": "system", "content": "Be a helpful assistant."},
            {"role": "user", "content": "Hi"},
        ],
        max_new_tokens=64,
        do_sample=False,
    )
    print(reply.text)

Continue one conversation by passing the returned memory state and only the new user turn. The wrapper omits BOS on a continuing memory stream, so it does not replay the entire prior context into the same recurrent state:

    next_reply = chat.generate_reply(
        [{"role": "user", "content": "Can you explain that more simply?"}],
        memory_state=reply.memory_state,
        max_new_tokens=64,
    )

For a completely new conversation, omit memory_state or call model.reset_memory_state(batch_size=1). Never share a user's fast memory state with another user/session. To persist a chat session outside the process, save reply.memory_state.state_dict() in trusted application storage and restore it with QZ1BrainMemoryState.from_state_dict(...). Move it to the active model device with memory_state.to(device) before reusing it. The state is versioned and bound to the exact checkpoint SHA-256 plus tokenizer fingerprint; it cannot be reused after switching to a different trained checkpoint or tokenizer. Incompatible formats, model identity, tensor dimensions or non-finite values are rejected. Keep the state private and scoped to one conversation. The controller/ALU dispatch is intentionally not enabled in this chat wrapper; it must remain disabled until independently verified Stage-2 targets train those heads.

## Held-out validation and best checkpoint

The training command requires two distinct manifest entries:
- split: "train" for the optimizer data;
- split: "validation" for held-out evaluation.

Both entries must be approved, versioned, licensed and SHA-256 verified. Training refuses identical train/validation file content and performs a disk-backed duplicate audit: normalized conversation hashes must be unique inside each split and no normalized conversation may occur in both train and validation. The audit applies Unicode NFKC normalization and whitespace collapsing before hashing. Train examples use deterministic bounded-buffer shuffling (--seed, --shuffle-buffer-size); the seed and buffer size are part of the checkpoint dataset fingerprint. Validation remains in stable file order.

At each completed epoch, evaluate_conversations computes assistant-only next-token loss and perplexity with fresh conversation state and the same chunk-boundary semantics as training. It writes:
- reports/validation.jsonl — one upserted record per epoch (retries do not append duplicate epoch records);
- checkpoints/latest_checkpoint.pt — most recent training state and exact data cursor;
- checkpoints/best_validation_checkpoint.pt and checkpoints/best_validation.json — the lowest validation-loss checkpoint observed so far;
- training_status.json — mutable progress, data cursor, dataset hashes, global step and latest/best checkpoint SHA-256.

The root manifest.json and SHA256SUMS remain immutable build-time provenance. The trainer and chat loader verify every static payload hash before use and fail closed if source, tokenizer, model config or initial weights have changed. Training progress is written to training_status.json so a checkpoint update does not invalidate the original build checksums. Dataset and checkpoint hashes are recorded in the mutable status file.

The epoch cursor advances only after held-out validation succeeds. If a runtime stops during validation, resume replays the uncommitted tail of that epoch and redoes its validation; it does not silently mark the epoch complete. Resume reads the latest checkpoint's epoch/batch cursor and uses the same epoch-derived shuffle seed to reconstruct the batch order. A short run with --max-steps 1 is a training smoke test; unless the dataset contains only one batch, it does not complete a training epoch and therefore does not produce a validation report.

Example Colab call, after both files and their approved manifest entries have been added:

    !python scripts/train_qz1_40m_conversations.py \
      --package /content/drive/MyDrive/QZ1-40M-Model \
      --train-jsonl train.jsonl \
      --validation-jsonl validation.jsonl \
      --device tpu --max-steps 1 --save-every 1

After the one-step device smoke test succeeds, omit --max-steps (or increase it deliberately) to train through epochs and obtain validation reports.

## Command-line chat

After at least one training checkpoint exists, launch the chat interface:

    python scripts/chat_qz1_40m.py \
      --package /content/drive/MyDrive/QZ1-40M-Model \
      --device cpu \
      --session-state /content/drive/MyDrive/QZ1-chat-session.pt

The CLI selects the best-validation checkpoint when present, otherwise the latest checkpoint. It refuses to run on the random step-zero initialization unless --allow-untrained is explicitly supplied for an interface smoke test. It also refuses a trained checkpoint that has not passed held-out validation unless --allow-unvalidated is explicitly supplied for debugging. /reset clears the recurrent memory; /exit closes the session. The optional session-state file stores only this conversation's portable recurrent memory, not model weights or chat transcripts. Its fingerprint binds it to the exact checkpoint SHA-256 and tokenizer fingerprint; switching checkpoints or tokenizers requires a fresh session. Keep it private and never reuse it for another user.

Chat inference is constrained to UTF-8 byte tokens plus the assistant message-end marker. Internal protocol IDs (tool, think, ALU, pad, role markers) cannot be emitted as user-visible text. The chat wrapper intentionally does not execute cognitive controller commands or Environment actions.

Trained checkpoints use PyTorch serialization. Only load a checkpoint created by this repository or another source you trust; never load arbitrary pickle-backed checkpoint files.

## What remains before this is a trained assistant

The initial package is a complete model/code/config container, not a complete learned capability. Before a quality claim:
1. add a licensed and deduplicated English conversation corpus with immutable provenance;
2. train the tokenizer only if and when replacing the fixed byte vocabulary is justified; this changes the vocabulary/model fingerprint and requires rebuilding;
3. complete and validate Stage 1 on the selected TPU;
4. implement the Brain-specific Stage-2 supervised THINK/CALL_ALU/EMIT traces using independent exact ALU verification;
5. implement Stage-3 verifier-backed rejection sampling and held-out evaluation;
6. finish Stage-4 wake/replay/SWR consolidation with immutable anchors and rollback;
7. test CPU/TPU/GPU save-resume parity and evaluate real chat quality, context retention, calibration and regression.

A successful package build or CI run proves code and packaging contracts, not that the model has learned conversations. The Environment remains a separate later deliverable.
