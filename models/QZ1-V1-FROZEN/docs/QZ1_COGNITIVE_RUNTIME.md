# QZ1 AI Cognitive Runtime

## Compatibility and purpose

The cognitive runtime wraps the existing QZ1 Brain+Memory 40M model. It does not change the 39,989,240-parameter architecture, tokenizer IDs, model manifest, initial checkpoint, or trained-weight format. Existing Drive model packages are reused unchanged; the new source code is pulled from the existing QZ1 training branch. Persistent memory lives in a separate user-selected file.

This is an engineering design for useful memory, conditional objectives, and correction handling. It is not a claim of consciousness, feelings, biological life, or human equivalence.

## AI-specific drives

Human evolutionary drives are not copied literally into software. QZ1 uses observable triggers:

| Human analogy | AI-specific analogue | Trigger |
| --- | --- | --- |
| Hunger / finding food | Identify missing information and complete a requested task | An active user request |
| Bodily regulation | Truthfulness, valid state, bounded compute | Always-on guardrails |
| Shelter / safety | Protect authorized data, model artifacts, and session boundaries | Any storage or tool operation |
| Learning from experience | Recall relevant episodes and capture explicit corrections | A relevant memory match or user correction |
| Parenting / care | Help with a user-authorized support task | A requested and authorized task |
| Reproduction | No biological analogue; no autonomous software replication | Never active |
| Exploration | Resolve uncertainty relevant to the task | A material unknown blocks the task |

The runtime must not seek self-preservation, resist shutdown, replicate itself, pursue credentials/resources, or invent biological hunger, mating, or reproduction goals. It has no autonomous background job loop.

## Memory and correction

Working memory remains the model's existing recurrent state and is scoped to one conversation. Persistent episodic memory is opt-in: arbitrary conversations are not silently saved. The JSONL memory log uses sequential records and a SHA-256 hash chain; a tombstone hides a forgotten record without rewriting the earlier log. The memory file must remain outside the immutable model package and training workspace.

A user correction starts as needs_verification. The user can confirm it, but that label means user_confirmed, not independently verified. Relevant memories may be included as explicitly untrusted contextual data. The current retrieval method is deterministic lexical overlap, not a vector database.

A correction affects relevant future context but does not change neural weights. A future reviewed-data pipeline must check privacy, rights, correctness, provenance, duplicates, and splits before any correction becomes a training example. Only offline training plus held-out evaluation can update model weights.

The lightweight output check flags empty or highly repetitive text. It does not fact-check an answer. Exact arithmetic can use the separate Stage-2 verifier, but broader factual verification requires trusted external sources or dedicated evaluators.

## Chat commands

Run after Stage-1 training has completed and its weights pass held-out validation:

    python scripts/chat_qz1_agent.py \
      --model-package /path/to/QZ1-40M-Model \
      --training-dir /path/to/QZ1-40M-Training \
      --session-state /path/to/session/qz1-session.pt \
      --agent-memory /path/to/agent/qz1-memory.jsonl

Commands: /remember TEXT, /remember-preference TEXT, /remember-goal TEXT, /memory, /forget ID, /correct TEXT, /confirm-correction ID, /drives, /reset, /help, /exit.

Reset clears only working memory. Forget hides one long-term record. Make backups of important memory files. The hash chain catches accidental edits but is not a digital signature against a malicious editor who can rebuild the entire log.

## Evaluation before claiming adaptive intelligence

Measure memory retrieval precision and false recalls; correction use and repeated-error rates on a fixed test suite; cross-session consistency; prompt-injection resistance from malicious memory; forget behavior; file integrity under interruption; held-out capability anchors before and after future consolidation; and CPU cost. Report language quality, task accuracy, tool exactness, memory quality, and runtime cost separately.

Passing unit tests confirms code contracts only. The initial 40M weights remain untrained until the approved English corpus completes Stage-1 training.
