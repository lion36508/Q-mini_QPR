#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Interactive chat CLI for a trained QZ1 40M Brain+Memory package."""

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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run interactive chat with a trained QZ1 40M package."
    )
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="trusted training checkpoint; defaults to best, then latest, then initial",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "tpu"), default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant. Reply clearly and accurately in English.",
    )
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="allow a step-zero random initialization for interface smoke tests only",
    )
    parser.add_argument(
        "--allow-unvalidated",
        action="store_true",
        help="allow a trained but not yet held-out-validated checkpoint for debugging",
    )
    parser.add_argument(
        "--session-state",
        type=Path,
        default=None,
        help="optional trusted path for portable per-conversation recurrent memory",
    )
    return parser.parse_args()


def resolve_session_state_path(
    package_dir: Path,
    requested_path: Path | None,
) -> Path | None:
    """Keep mutable user-session state outside the immutable model package."""
    if requested_path is None:
        return None
    package = package_dir.expanduser().resolve()
    resolved = requested_path.expanduser().resolve()
    try:
        resolved.relative_to(package)
    except ValueError:
        pass
    else:
        raise ValueError(
            "session-state must be outside the model package so it cannot overwrite weights or release files"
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

    package = args.package.expanduser().resolve()
    session_state_path = resolve_session_state_path(
        package, args.session_state
    )
    checkpoint = args.checkpoint
    if checkpoint is None:
        preferred = (
            package / "checkpoints" / "best_validation_checkpoint.pt",
            package / "checkpoints" / "latest_checkpoint.pt",
        )
        checkpoint = next((path for path in preferred if path.is_file()), None)

    if args.device == "tpu":
        try:
            import torch_tpu  # noqa: F401 - registers native TPU device
        except ImportError as exc:
            raise RuntimeError(
                "device=tpu requires torch_tpu in a provisioned TPU runtime"
            ) from exc
        device = torch.device("tpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device=cuda requested but CUDA is unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model, tokenizer, metadata = load_qz1_model_from_package(
        package,
        checkpoint_path=checkpoint,
    )
    if not metadata["trained"] and not args.allow_untrained:
        raise RuntimeError(
            "This package has no trained checkpoint. Train it first; "
            "use --allow-untrained only for an interface smoke test."
        )
    if (
        metadata["trained"]
        and not metadata["validated"]
        and not args.allow_unvalidated
    ):
        raise RuntimeError(
            "The selected checkpoint has not completed held-out validation. "
            "Use the best-validation checkpoint or pass --allow-unvalidated "
            "only for debugging."
        )
    model.to(device)
    chat = QZ1BrainMemoryGenerator(model, tokenizer)
    memory_state = model.initial_memory_state(batch_size=1)
    if session_state_path is not None and session_state_path.is_file():
        session_payload = torch.load(
            session_state_path,
            map_location="cpu",
            weights_only=True,
        )
        memory_state = QZ1BrainMemoryState.from_state_dict(session_payload).to(device)
        if memory_state.batch_size not in (None, 1):
            raise ValueError("saved session state is not a single-conversation state")

    print(
        f"QZ1 Brain+Memory 40M | trained={metadata['trained']} "
        f"| validated={metadata['validated']} | step={metadata['step']} "
        f"| device={device} | parameters={metadata['parameter_count']:,}"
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
