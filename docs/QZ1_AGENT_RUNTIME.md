# QZ1 adaptive agent runtime: AI goals, memory and correction learning

## Keep the original Brain

The existing QZ1 40M neural architecture and the step-zero checkpoint are preserved. The agent runtime wraps the same Brain; it does not silently reinitialize it or add parameters. The runtime lives in src/qz1/agent_runtime_40m.py and can be used through scripts/chat_qz1_agent.py.

Use the separate runtime after the model has completed Stage-1 training and passed held-out validation. The step-zero checkpoint is only for interface smoke tests; its generated replies are not meaningful assistant behavior.

## AI-specific goals

QZ1's event-triggered drive engine activates bounded instrumental objectives when their triggers occur:

- A user request activates complete_current_user_task.
- A user correction activates inspect_user_correction.
- Relevant saved memories activate recall_relevant_experience.
- A constrained CPU/context budget activates reduce_compute_within_task.
- A verification/evidence request activates resolve_uncertainty_with_evidence.
- Every turn activates a pre-response self-check and preserves user-authorized memory integrity.
- Truthfulness and the AI charter remain active on every turn.

The hard boundaries explicitly reject biological survival, hunger, mating and reproduction drives; resistance to shutdown; evading limits; self-replication; resource seeking; and action outside the user's authorization. This is a policy/controller scaffold, not consciousness and not proof that the neural network has learned these objectives.

## Memory and correction lifecycle

Long-term memory is opt-in. The user explicitly starts the chat with --agent-memory PATH. The append-only JSONL log has a bounded size and record count, a sequence number, a SHA-256 hash chain, file locking on supported systems, symlink rejection, fsync, and tombstones for forgetting.

The memory types include notes, preferences, goals and corrections. User-stated memories can be retrieved as fallible context. Recalled content is clearly marked as untrusted data and cannot override the AI charter. Pending corrections are deliberately excluded from retrieval.

After an answer:

1. /correct CORRECTED_TEXT captures the last question, previous answer and proposed correction as needs_verification.
2. /corrections lists pending records for inspection.
3. /confirm-correction ID promotes a reviewed correction to user_confirmed. /forget ID rejects or removes an active record from recall by appending a tombstone.
4. /export-learning exports only active user_confirmed correction records into the standard QZ1 messages-only JSONL format and writes a sidecar with the JSONL SHA-256 and pending_manual_review status.

Export is not training. User confirmation is not independent fact verification. The resulting file must be reviewed, assigned a provenance/license decision, split without leakage, and evaluated against held-out anchor data before any correction fine-tuning or checkpoint promotion. The exporter does not edit dataset_manifest.json and does not change model weights.

## CPU Colab chat command

After Stage 1 is complete, run:

    cd /content/Q-mini_QPR && python scripts/chat_qz1_agent.py \
      --model-package /content/drive/MyDrive/QZ1-40M/model/QZ1-40M-Model \
      --training-dir /content/drive/MyDrive/QZ1-40M/training/QZ1-40M-Training \
      --agent-memory /content/drive/MyDrive/QZ1-40M/experience/qz1-memory.jsonl \
      --session-state /content/drive/MyDrive/QZ1-40M/session/qz1-agent-session.pt

Commands:

- /remember TEXT — save a user-stated note.
- /remember-preference TEXT — save a user preference.
- /remember-goal TEXT — save a user goal for later context.
- /memory — inspect active memories, including pending correction records.
- /correct TEXT — propose a correction to the last answer.
- /corrections — inspect pending corrections.
- /confirm-correction ID — user-confirm a reviewed correction.
- /forget ID — hide a memory/correction with an append-only tombstone.
- /export-learning — export confirmed corrections for manual training review.
- /drives — inspect active conditional goals and hard boundaries.
- /reset — clear only working memory; long-term memory remains.
- /exit — close chat.

The JSONL memory file is plain text and not encrypted. Keep the Google Drive folder private; do not store passwords, recovery codes, payment details or other secrets in it.
