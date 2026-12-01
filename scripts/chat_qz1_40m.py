#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU chat CLI for a separately built QZ1 model and PyTorch training workspace."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from qz1.brain_memory_40m import QZ1BrainMemoryState
from qz1.generation_40m import (
    QZ1BrainMemoryGenerator,
    load_qz1_model_from_package,
)
from qz1_training.inference import load_trained_qz1_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CPU chat using an immutable QZ1 model and optional separate training workspace."
    )
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=None,
        help="separate training workspace; best validated weights are preferred",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant. Reply clearly and accurately in English.",
    )
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="allow step-zero random initialization for interface smoke tests only",
    )
    parser.add_argument(
        "--allow-unvalidated",
        action="store_true",
        help="allow the latest training weights before held-out validation, for debugging only",
    )
    parser.add_argument(
        "--session-state",
        type=Path,
        default=None,
        help="optional path for this conversation's recurrent state",
    )
    return parser.parse_args()


def resolve_session_state_path(
    model_package_dir: Path,
    training_dir: Path | None,
    requested_path: Path | None,
) -> Path | None:
    """Keep mutable session state outside both model and training artifacts."""
    if requested_path is None:
        return None
    resolved = requested_path.expanduser().resolve()
    protected_roots = [model_package_dir.expanduser().resolve()]
    if training_dir is not None:
        protected_roots.append(training_dir.expanduser().resolve())
    for root in protected_roots:
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        raise ValueError(
            "session-state must be outside both the immutable model package and training workspace"
        )
    if resolved.exists() and resolved.is_dir():
        raise IsADirectoryError(resolved)
    return resolved


def _atomic_save_state(path: Path, state: QZ1BrainMemoryState) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(state.state_dict(), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    args = _parse_args()
    if isinstance(args.max_new_tokens, bool) or args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens must be positive")

    model_package = args.model_package.expanduser().resolve()
    training_dir = (
        args.training_dir.expanduser().resolve()
        if args.training_dir is not None else None
    )
    session_state_path = resolve_session_state_path(
        model_package, training_dir, args.session_state
    )

    if training_dir is not None:
        model, tokenizer, metadata = load_trained_qz1_model(
            model_package, training_dir, prefer_best=True
        )
    else:
        model, tokenizer, metadata = load_qz1_model_from_package(model_package)

    if not metadata["trained"] and not args.allow_untrained:
        raise RuntimeError(
            "No trained model weights are available. Train in a separate workspace first; "
            "use --allow-untrained only for an interface smoke test."
        )
    if (
        metadata["trained"]
        and not metadata["validated"]
        and not args.allow_unvalidated
    ):
        raise RuntimeError(
            "The selected model weights have not passed held-out validation. "
            "Complete validation or pass --allow-unvalidated only for debugging."
        )

    # This chat command intentionally stays on CPU, matching the current
    # model-build and training workflow.
    device = torch.device("cpu")
    model.to(device)
    chat = QZ1BrainMemoryGenerator(model, tokenizer)
    memory_state = model.initial_memory_state(batch_size=1)
    if session_state_path is not None and session_state_path.is_file():
        session_payload = torch.load(
            session_state_path,
            map_location="cpu",
            weights_only=True,
        )
        memory_state = QZ1BrainMemoryState.from_state_dict(session_payload)
        if memory_state.batch_size not in (None, 1):
            raise ValueError("saved session state is not a single-conversation state")
        if memory_state.model_fingerprint != model.session_fingerprint:
            raise ValueError("saved session state belongs to a different model checkpoint")

    print(
        f"QZ1 Brain+Memory 40M | trained={metadata['trained']} "
        f"| validated={metadata['validated']} | step={metadata['step']} "
        f"| device=cpu | parameters={metadata['parameter_count']:,}"
    )
    if not metadata["trained"]:
        print("WARNING: random initialization only; output is not a trained assistant.")
    print("Commands: /reset starts a clean conversation, /exit closes chat.")

    first_turn = memory_state.batch_size is None or all(
        state is None for state in memory_state.layer_states
    )
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text == "/exit":
            break
        if user_text == "/reset":
            memory_state = model.reset_memory_state(batch_size=1)
            first_turn = True
            print("Conversation memory reset.")
            continue

        if first_turn:
            messages = [
                {"role": "system", "content": args.system_prompt},
                {"role": "user", "content": user_text},
            ]
        else:
            messages = [{"role": "user", "content": user_text}]

        reply = chat.generate_reply(
            messages,
            memory_state=memory_state,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
        memory_state = reply.memory_state
        first_turn = False
        print("Assistant:", reply.text if reply.text else "[no text generated]")

        if session_state_path is not None:
            _atomic_save_state(session_state_path, memory_state)

    if session_state_path is not None:
        _atomic_save_state(session_state_path, memory_state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
