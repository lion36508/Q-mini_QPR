# QZ1 Advanced language and cognitive training strategy

## Scope and honest model status

The fresh Drive package is an **initialized, untrained** QZ1 Advanced Brain v2 package. The base Brain+Memory is 39,989,240 parameters; the Advanced wrapper adds trainable memory and planning modules. Always read the measured total from `advanced_config.json` / the package manifest at runtime (the current Advanced build reports about 44.2M parameters). A parameter count is not a language-capability score.

The QZ1 language path uses a fixed 272-ID vocabulary:
- IDs 0–255 are raw UTF-8 byte values.
- IDs 256–271 are protocol/control IDs.
- There is no BPE tokenizer in this path. **One ordinary UTF-8 byte is one model token.**

Consequently, do not multiply QZ1's byte count by an assumed 3.5–4 bytes/BPE-token ratio. That conversion belongs to a different tokenizer.

## Chinchilla is a planning heuristic, not a pass/fail law

Hoffmann et al. (2022) empirically studied compute-optimal scaling for Transformer language models and showed that model size and training tokens should scale together. The paper's Chinchilla run used a 70B-parameter Transformer trained on 1.4T tokens. The often-quoted ~20 training tokens per parameter is a useful rough planning heuristic, not a universal minimum and not a guarantee of a particular spelling, reasoning, or chat score. QZ1 is a recurrent/delta-memory architecture; the Transformer scaling fit is not a validated QZ1 performance curve.

For an illustrative 44,203,943-parameter Advanced package:

- 20 × parameters ≈ **884,078,860 byte-token exposures** under QZ1's one-byte/one-token representation.
- 3,000,000,000 byte tokens would be about **67.9 exposures per parameter**, not a Chinchilla requirement.
- If an earlier corpus-size figure of 2.36M bytes is confirmed from the actual source files, it is about **0.267%** of the 884M rule-of-thumb *count*. That comparison still says nothing directly about model quality.

The trainer samples random fixed-length windows from the training byte stream with replacement. It therefore reports two different quantities:
1. **Unique training corpus bytes** — the measured size of the approved `train.bin` file.
2. **Training byte-token exposures** — `optimizer_steps × batch_size × sequence_length`; a byte may be seen repeatedly.

Do not label exposures as unique bytes, unique tokens, or fresh data. The trainer status and metric records now include `training_byte_tokens_seen`, `pretraining_train_corpus_bytes`, `pretraining_token_unit=utf8_byte`, and `byte_tokens_seen_per_parameter`.

With the current Stage-0 pilot defaults (batch 4, sequence length 512, 100,000 optimizer steps), the run processes **204,800,000 byte-token exposures**. That is about 4.63 exposures per parameter for a 44.2M package, but it is not 204.8M unique bytes. It is a pilot budget, not a promised final training target. Measure validation loss, byte-level perplexity/bits-per-byte, throughput, GPU memory and held-out text quality before deciding whether to extend training.

## Curriculum

### Stage 0 — English raw-byte causal pretraining

Train the causal next-byte objective on licensed, clean, deduplicated English text. QZ1 learns UTF-8 byte sequences directly; it is not learning a BPE vocabulary. The generic `.txt` preparation tool checks exact source-file hash overlap and duplicate files, but it does not perform paragraph-level or semantic deduplication; the supplied corpus must already be cleaned and deduplicated. Use a separate validation split from the same declared source/version, with hashes in the approved manifest.

TinyStories is an optional narrow starting corpus for simple short-story language. Its published dataset is a synthetic short-story corpus; it is not a human casual-conversation dataset. Its paper reports its own tokenizer's token counts, which must not be copied into QZ1's byte-count field. The pinned TinyStories importer verifies the source files and creates raw UTF-8 byte streams, and leaves them `pending_review` by default. Review the exact source revision, CDLA-Sharing-1.0 terms, sample text, split hashes and intended use before explicitly approving.

### Stage 1 — human conversational supervised fine-tuning

Fine-tune on distinct, human-authored or otherwise accurately described English conversations. The tokenizer applies assistant-only loss by default: user/system messages provide context, and assistant messages provide next-token targets. Use full multi-turn exchanges, varied greetings, follow-up questions, ordinary daily-life topics, corrections and natural dialogue; do not repeat a few hundred prompts to imitate a larger corpus.

A dataset-neutral importer now accepts your own train/validation JSONL pair. Each line must be:
```json
{"messages":[
  {"role":"user","content":"Hi, how are you?"},
  {"role":"assistant","content":"I'm doing well, thanks. How are you?"}
]}
```

The importer validates the real QZ1 message tokenizer schema, strict UTF-8/JSONL, non-empty assistant supervision, unique conversations and train/validation leakage. It records exact source, license, immutable revision, SHA-256 and split. The trainer selects a fixed-seed reservoir sample across the complete validation JSONL at each checkpoint, rather than always evaluating the first rows. The same held-out sample is reused for checkpoint comparisons; the configured evaluation sample size is a bounded checkpoint-selection proxy, not a substitute for a final full-split benchmark.  It does **not** automatically detect or remove private data, PII, unsafe content or copyright problems; review and sanitize the corpus before approval. By default the manifest is `pending_review`; `--approval APPROVE` is an explicit reviewer assertion, not an automatic quality check.

The importer refuses to silently mix custom chat data with an existing OASST1 manifest. Choose one dataset pair for a workspace, or prepare a separately audited combined corpus and manifest.

### Stage 2 — verified controller and Exact ALU traces

The advanced cognitive-trace trainer is separate from language-only SFT. It consumes verified THINK/CALL_ALU/EMIT traces, executes/validates ALU operations independently, and trains controller decisions and exact-result feedback. The new `scripts/prepare_qz1_advanced_cognitive_data.py` importer validates every source record with both the QZ1 ExactScratchpad and an independent Python integer/Fraction oracle before staging. It records its own `cognitive_dataset_manifest.json`, so it does not overwrite the Stage-1 conversation manifest. It rejects incorrect expected results, unsupported operations, invalid registers, duplicates and train/validation leakage. The manifest remains pending review by default.

The trace schema contains `input_ids`, optional exact `initial_registers`, and token-aligned `actions`. A `CALL_ALU` record supplies `opcode`, `src1`, `src2`, `dst`, and `expected_result`; rational values use integer numerator/denominator pairs. Floating-point targets are rejected. Each `CALL_ALU` must be followed by at least one token, both for exact-result teacher forcing and for the optional future-state planner objective.

After Stage 0 and Stage 1 have been promoted, `scripts/train_qz1_advanced_cognitive_traces.py` can train the controller and exact-number feedback encoder (language/backbone frozen by default). The optional `--train-planner --planner-loss-weight 0.1` adds a self-supervised future-state prediction objective: an earlier segment's planner state predicts a detached final hidden state from a later segment of the same verified trace. The trainer logs the SmoothL1 prediction loss and cosine similarity separately from controller accuracy. This is latent representation prediction, not a proof of goal-directed planning or task success. Planner training is disabled by default and is included in the checkpoint/data fingerprint when enabled. When active, best-checkpoint selection combines held-out controller macro accuracy with the weighted planner loss, and both metrics are saved in status/checkpoint metadata. Promotion validates that the selected best checkpoint's optimizer step is positive and no later than the completed run's latest step; the two steps need not be equal. Checkpoints remain in the training workspace. Inspect held-out controller accuracy and planner metrics, then explicitly promote with `scripts/promote_qz1_advanced_checkpoint.py --stage cognitive`. Training ordinary chat text does **not** automatically teach the ALU, planner, or tool-use controller.

Require exact output match, command/opcode/register accuracy, invalid-command rejection, bounded tool-call behavior and held-out arithmetic-template evaluation. The ExactScratchpad's deterministic arithmetic is a runtime component; a language loss alone cannot certify arithmetic accuracy. Verifying labels before training is not a guarantee that the learned controller will always choose the correct action at inference.

### Stage 3 and consolidation

Rejection sampling and sleep/replay consolidation are later, gated techniques. Use an independent verifier and anchor set; never use model confidence as ground truth. Keep the cognitive controller and consolidation pipeline disabled until its supervised traces and calibration tests pass. Do not conflate short-term recurrent memory with a durable learned user profile.

## Evaluation gates before promotion

Promote only a checkpoint that improves a **held-out** validation objective and passes the applicable acceptance suite. Record and compare:

- raw-byte validation loss, perplexity and bits per byte;
- training corpus bytes separately from byte-token exposures;
- spelling/character error rate on a fixed held-out English set;
- grammar and response-quality ratings on fixed prompts, blinded to checkpoint identity where possible;
- multi-turn consistency and follow-up handling;
- context retrieval after intervening turns and reset isolation between conversations;
- Exact ALU exact-match and controller command accuracy on held-out templates;
- generation samples and latency / memory usage on the intended device.

Use a fixed seed, immutable data hashes, exact source commit, tokenizer fingerprint, model manifest hash, optimizer/precision settings and resumable Drive checkpoints. Compare against the step-zero model and simple baselines. Do not report a 10×–20× intelligence gain, 95%/98% spelling, an 8/10 assistant score or 100% mathematical correctness unless a defined, independently reproducible evaluation actually measures it.

## Reproducible commands

Prepare TinyStories in the separate dataset folder; the first run is pending review:

```bash
python scripts/import_tinystories_english.py \
  --training-dir /path/to/QZ1-Advanced-Training \
  --dataset-dir /path/to/QZ1-Advanced-Fresh-Model/datasets/tinystories
```

After reviewing source/license/terms, files and sample content, explicitly approve:

```bash
python scripts/import_tinystories_english.py \
  --training-dir /path/to/QZ1-Advanced-Training \
  --dataset-dir /path/to/QZ1-Advanced-Fresh-Model/datasets/tinystories \
  --approval APPROVE
```

Prepare a custom human-chat corpus in a workspace that does not already contain another conversation manifest:

```bash
python scripts/prepare_qz1_conversation_data.py \
  --train-jsonl /path/to/chat-train.jsonl \
  --validation-jsonl /path/to/chat-validation.jsonl \
  --training-dir /path/to/QZ1-Advanced-Training \
  --source "Exact corpus name and URL" \
  --license "Exact license identifier" \
  --revision "Immutable dataset revision"
```

Inspect the data and manifest, then re-run the exact command with `--approval APPROVE`. The approval rerun revalidates hashes and split contents and does not rewrite the staged JSONL files.

After both Stage-0 and Stage-1 manifests are approved, the Colab pipeline can start/resume training and promotes each stage only after its configured held-out validation completes. Select a GPU runtime; CPU-only Torch is suitable for package checks, not a practical full 44M training run. The current Colab workflow explicitly requests CUDA and leaves training disabled until the user enables the final cell.

## References

- Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022): https://arxiv.org/abs/2203.15556
- Eldan & Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* (2023): https://arxiv.org/abs/2305.07759
- TinyStories dataset card and license: https://huggingface.co/datasets/roneneldan/TinyStories
