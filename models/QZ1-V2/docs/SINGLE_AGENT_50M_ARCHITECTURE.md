# QZ1 V2 — Single-Agent 50M Architecture

**Model identity:** `qz1-v2-single-agent-50m`  
**Runtime agent count:** exactly one in this phase  
**Trainable parameter count:** 49,992,266 (50M class)  
**Backbone:** attention-free recurrent Delta memory  
**Status:** implemented research architecture; not trained.

## Scope fixed by the project owner

The first QZ1 V2 model is **50M**, not 2M–5M. The first runtime contains
**one agent only**. There is no multi-agent scheduler, agent pool, 16-agent
runtime or inter-agent communication in this phase. Training batches are
ordinary independent examples; the live runtime enforces batch size one and
owns one stream of recurrent state. Additional agents are deferred until a
measured need is established.

## Neural cortex and parameter ledger

Default `SingleAgentCortexConfig`:

| Component | Configuration |
|---|---:|
| Token vocabulary | 272 IDs |
| Model width | 512 |
| Recurrent blocks | 16 |
| Memory heads | 8 |
| Key/value dimensions | 64 / 64 per head |
| SwiGLU hidden width | 1,322 |
| Sensory feature width | 128 |
| Resource/vitals feature width | 16 |
| Typed action proposals | 8 |
| Normalization | RMSNorm |
| Cross-token computation | recurrent Delta memory; no self-attention |

`SingleAgent50MCortex.parameter_count()` is tested against **49,992,266**.
The output vocabulary projection is tied to the token embedding. External
experience records, reflex rules and runtime memory states are not trainable
parameters and are not counted in the 50M total.

## Tokenizer contract\n\nThe default 272-ID vocabulary consists of literal UTF-8 bytes 0–255 and 16 fixed structural IDs: PAD, EOS, BOS, UNK, SYSTEM, USER, ASSISTANT, TOOL, IMAGE, AUDIO, VIDEO, OBSERVATION, ACTION, VITALS, MEMORY and END. The tokenizer has no learned merges; one Unicode text string is encoded as its UTF-8 byte sequence. Message encoding uses BOS, a role token, message bytes and EOS. The vocabulary and special-token list are pinned by a SHA-256 fingerprint.\n\n## Processing order

1. **Layer 0 — instinct/reflex:** check validated safety telemetry before
   neural inference. Sensor failure or actuator faults request a safe stop;
   a configured damage/collision threshold may request withdrawal. Reflexes
   return typed recommendations and bypass the cortex; they never directly
   actuate equipment.
2. **Layer 1 — homeostasis/resource monitor:** resource, fatigue/thermal,
   damage and available compute signals yield a bounded compute scale, pause
   decision or support request. These are system telemetry, not simulated
   human feelings.
3. **Layer 2 — one-shot threat association:** only caller-verified events can
   be stored in a non-gradient vector table. The proposed cosine threshold
   0.78 is configurable and unvalidated; a match creates a caution signal,
   not an unconditional action. Entries can be forgotten to correct false
   positives.
4. **Layer 3 — 50M neural cortex:** token, sensory, vitals and recalled
   experience context feed 16 recurrent Delta blocks. It proposes next-token
   logits, typed action logits, value and uncertainty. Action logits are not
   automatically executed.
5. **Layer 4 — episodic storage:** experience storage is opt-in and requires
   explicit consent. Records contain a compact observation embedding, action,
   outcome, prediction error, optional threat tag and context vector.
6. **Offline surprise replay:** the store can select the highest prediction
   error records (1% default) for a separately launched offline training job.
   Selection itself does not train or mutate model weights.

## 5-TB storage plan and its limit

5 TB is a capacity target, not a retrieval-latency guarantee. The included
SQLite backend is an exact small-scale correctness reference with O(N*d)
retrieval; it is not a practical 5-TB nearest-neighbour index. A large
deployment needs object storage for durable records, a separate approximate
nearest-neighbour index, a bounded local cache, and explicit provenance,
retention, deletion, backup and index-rebuild policies. Google Drive is
appropriate for backup/bulk storage, not as the hot vector-search index.

## Training gates still required

This is an implemented architecture, not a trained assistant. Before claiming
useful agent behaviour, the project still needs a V2 tokenizer/EOS contract,
licensed data manifest, trainer and strict checkpoint resume, real training,
held-out language and memory evaluation, multi-seed ablations, and measured
CPU/GPU latency, memory, energy and retrieval performance. No 10–15x speedup,
0.1ms system response, human-like fear equivalence or millisecond 5-TB search
is claimed.
