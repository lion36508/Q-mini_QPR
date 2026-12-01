#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Fisher-weighted Q5 consolidation of verified QZ1 GridWorld replay.

This runner never mutates the immutable model package. It loads an authenticated
GridWorld checkpoint, samples terminal-aware replay, estimates log-policy
gradients for the environment action head, performs a bounded five-symbol
shadow-residual update, and compares the updated policy on the same held-out
seed set. Regression causes an in-memory rollback and a non-promotable report.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from torch.nn import functional as F

from qz1.advanced_brain_40m import load_qz1_advanced_package
from qz1.package_integrity import sha256_file
from qz1.swr_replay import FisherSleepConsolidator, HippocampalReverseSWRReplay
from qz1.conversation_tokenizer import ByteConversationTokenizer
from qz1_training.workspace import ensure_workspace_directory, verify_workspace_binding, workspace_file_path
from qz1_simulation import GridWorldConfig, QZ1GridWorld
from train_qz1_advanced_gridworld import _episode


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    return value


def _atomic_torch_save(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(_cpu_tree(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return sha256_file(path)


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    if path.is_symlink():
        raise ValueError(f"status target cannot be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError("device must be auto, cuda or cpu; TPU requires a separate torch_xla backend")


def _sync_cpu_evaluator(training_model, evaluation_model) -> None:
    """Copy candidate weights to a CPU-only deterministic policy evaluator."""
    state = {
        name: value.detach().to(device="cpu")
        if isinstance(value, torch.Tensor) else value
        for name, value in training_model.state_dict().items()
    }
    evaluation_model.load_state_dict(state, strict=True)
    evaluation_model.eval()


def _evaluate(model, tokenizer, *, device: torch.device, seed: int, episodes: int):
    was_training = model.training
    model.eval()
    rewards = []
    successes = []
    steps = []
    env = QZ1GridWorld(GridWorldConfig())
    try:
        with torch.no_grad():
            for index in range(episodes):
                result = _episode(
                    model, env, tokenizer,
                    device=device,
                    seed=seed + index,
                    greedy=True,
                )
                rewards.append(result["total_reward"])
                successes.append(float(result["success"]))
                steps.append(result["steps"])
    finally:
        model.train(was_training)
    return {
        "mean_reward": sum(rewards) / len(rewards),
        "success_rate": sum(successes) / len(successes),
        "mean_steps": sum(steps) / len(steps),
        "episodes": episodes,
    }


def _same_replay_state(left: dict[str, object], right: dict[str, object]) -> bool:
    """Compare two validated replay snapshots, including every state tensor."""
    for key in (
        "format", "capacity", "discount", "lambda_td",
        "priority_exponent", "importance_exponent", "eps",
    ):
        if left.get(key) != right.get(key):
            return False
    left_items, right_items = left.get("items"), right.get("items")
    if not isinstance(left_items, list) or not isinstance(right_items, list):
        return False
    if len(left_items) != len(right_items):
        return False
    for first, second in zip(left_items, right_items):
        if not isinstance(first, dict) or not isinstance(second, dict):
            return False
        if set(first) != set(second):
            return False
        for key, value in first.items():
            other = second[key]
            if isinstance(value, torch.Tensor):
                if not isinstance(other, torch.Tensor) or not torch.equal(value, other):
                    return False
            elif value != other:
                return False
    return True


def _load_source_checkpoint(training_dir: Path, binding: dict[str, object]):
    status_path = workspace_file_path(training_dir, "advanced_gridworld_status.json")
    if status_path.is_symlink() or not status_path.is_file():
        raise FileNotFoundError("GridWorld training status is missing")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if (
        not isinstance(status, dict)
        or status.get("format") != "qz1-advanced-gridworld-status-v1"
        or status.get("training_started") is not True
        or status.get("model_manifest_sha256") != binding["model_package_manifest_sha256"]
        or status.get("training_is_complete") is not True
    ):
        raise ValueError("GridWorld training status does not match this advanced package")
    relative = status.get("checkpoint")
    if not isinstance(relative, str) or not relative.startswith("checkpoints/advanced/") or ".." in Path(relative).parts:
        raise ValueError("GridWorld checkpoint path is invalid")
    path = (training_dir / relative).resolve()
    try:
        path.relative_to(training_dir.resolve())
    except ValueError as exc:
        raise ValueError("GridWorld checkpoint escapes the training workspace") from exc
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    if status.get("checkpoint_sha256") != sha256_file(path):
        raise ValueError("GridWorld checkpoint SHA-256 mismatch")
    replay_relative = status.get("replay")
    replay_digest = status.get("replay_sha256")
    if not isinstance(replay_relative, str) or not replay_relative.startswith("experiences/") or ".." in Path(replay_relative).parts:
        raise ValueError("GridWorld replay path is invalid")
    replay_path = (training_dir / replay_relative).resolve()
    try:
        replay_path.relative_to(training_dir.resolve())
    except ValueError as exc:
        raise ValueError("GridWorld replay escapes the training workspace") from exc
    if replay_path.is_symlink() or not replay_path.is_file():
        raise FileNotFoundError(replay_path)
    if not isinstance(replay_digest, str) or sha256_file(replay_path) != replay_digest:
        raise ValueError("GridWorld replay file SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("GridWorld checkpoint payload must be an object")
    expected = {
        "format": "qz1-advanced-gridworld-training-v1",
        "architecture": "QZ1-Brain-Memory-40M-Advanced-v2",
        "model_manifest_sha256": binding["model_package_manifest_sha256"],
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"GridWorld checkpoint identity mismatch for {key}")
    if not isinstance(payload.get("replay_state"), dict):
        raise ValueError("GridWorld checkpoint has no replay state")
    replay = HippocampalReverseSWRReplay(capacity=128)
    replay.load_state_dict(payload["replay_state"])
    external_replay_payload = torch.load(
        replay_path, map_location="cpu", weights_only=True
    )
    if not isinstance(external_replay_payload, dict):
        raise ValueError("external replay file payload is malformed")
    external_replay = HippocampalReverseSWRReplay(capacity=128)
    external_replay.load_state_dict(external_replay_payload)
    if not _same_replay_state(replay.state_dict(), external_replay.state_dict()):
        raise ValueError("embedded and separately saved GridWorld replay states disagree")
    if len(replay) < 4:
        raise ValueError("at least four replay transitions are required for consolidation")
    return path, payload, status, replay


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=5521)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--fisher-damping", type=float, default=1e-2)
    parser.add_argument("--commit-fraction", type=float, default=0.25)
    parser.add_argument("--max-mean-reward-drop", type=float, default=0.05)
    parser.add_argument("--max-success-rate-drop", type=float, default=0.05)
    args = parser.parse_args()

    for name in ("batch_size", "eval_episodes"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("learning_rate", "fisher_damping", "commit_fraction", "max_mean_reward_drop", "max_success_rate_drop"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite numeric")
    if args.learning_rate <= 0 or args.fisher_damping <= 0 or not 0 < args.commit_fraction <= 1:
        raise ValueError("invalid Fisher/Q5 settings")
    if args.max_mean_reward_drop < 0 or args.max_success_rate_drop < 0:
        raise ValueError("regression tolerances must be non-negative")

    model_dir = args.model_package.expanduser().resolve()
    training_dir = args.training_dir.expanduser().resolve()
    binding = verify_workspace_binding(training_dir, model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    integration = manifest.get("advanced_integration")
    history = integration.get("training_history", []) if isinstance(integration, dict) else []
    if (
        not isinstance(integration, dict)
        or integration.get("training_status") != "trained"
        or not isinstance(history, list)
        or not any(isinstance(row, dict) and row.get("stage") == "conversation" for row in history)
    ):
        raise ValueError("replay consolidation requires promoted English conversation weights")
    device = _select_device(args.device)
    model = load_qz1_advanced_package(str(model_dir), device=device)
    # Policy-gradient/Fisher calculations use CUDA. Held-out environment
    # evaluation uses a separately loaded CPU-only model copy.
    cpu_evaluation_model = load_qz1_advanced_package(str(model_dir), device="cpu")
    tokenizer = ByteConversationTokenizer.load(model_dir / "tokenizer.json")
    source_path, source, grid_status, replay = _load_source_checkpoint(training_dir, binding)
    if source.get("model_parameter_count") != model.parameter_count(trainable_only=False):
        raise ValueError("GridWorld checkpoint parameter count mismatch")
    episode = source.get("episode")
    if isinstance(episode, bool) or not isinstance(episode, int) or episode <= 0:
        raise ValueError("GridWorld checkpoint episode count is invalid")
    model.load_state_dict(source["model_state"], strict=True)
    model.load_replay_state_dict(source["replay_state"])
    _sync_cpu_evaluator(model, cpu_evaluation_model)

    status_path = workspace_file_path(training_dir, "advanced_replay_status.json")
    latest_path = ensure_workspace_directory(training_dir, "checkpoints/advanced") / "replay-best.pt"
    if status_path.exists() or latest_path.exists():
        raise FileExistsError("replay consolidation already exists; archive it before starting a new run")
    if status_path.is_symlink() or latest_path.is_symlink():
        raise ValueError("replay consolidation outputs cannot be symlinks")

    evaluation_seed = args.seed + 1_000_000
    baseline = _evaluate(
        cpu_evaluation_model, tokenizer, device=torch.device("cpu"),
        seed=evaluation_seed, episodes=args.eval_episodes,
    )

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    batch = replay.sample(args.batch_size, generator=generator, device=device)
    action_parameters = list(model.environment_action_head.parameters())
    grad_rows = [[] for _ in action_parameters]
    for index in range(batch.states.shape[0]):
        model.zero_grad(set_to_none=True)
        logits = model.environment_action_head(batch.states[index:index + 1]).float()
        log_probability = F.log_softmax(logits, dim=-1)[0, batch.actions[index]]
        gradients = torch.autograd.grad(
            log_probability, action_parameters, retain_graph=False, create_graph=False
        )
        for target, gradient in zip(grad_rows, gradients):
            target.append(gradient.detach())
    stacked_gradients = [torch.stack(rows, dim=0) for rows in grad_rows]
    advantages = batch.returns.float() - batch.values.float()
    importance = batch.importance_weights.float()

    before_parameters = [parameter.detach().clone() for parameter in action_parameters]
    consolidator = FisherSleepConsolidator(
        action_parameters,
        fisher_decay=0.95,
        fisher_damping=args.fisher_damping,
        learning_rate=args.learning_rate,
        commit_fraction=args.commit_fraction,
    )
    # Derive per-coordinate scales from the same first-step Fisher/shadow
    # estimate used by the consolidator, leaving representable headroom while
    # avoiding one coarse global scale for the entire action head.
    scales = []
    for parameter, gradients in zip(action_parameters, stacked_gradients):
        weighted = (
            importance.to(dtype=parameter.dtype)
            * advantages.to(dtype=parameter.dtype)
        ).reshape((args.batch_size,) + (1,) * parameter.ndim)
        policy_gradient = (weighted * gradients.to(dtype=parameter.dtype)).mean(dim=0)
        fisher_sample = gradients.to(dtype=parameter.dtype).square().mean(dim=0)
        fisher_initial = fisher_sample * (1.0 - 0.95)
        estimated_delta = args.learning_rate * policy_gradient / (
            fisher_initial + args.fisher_damping
        )
        estimated_candidate = parameter.detach() + estimated_delta
        scale = (estimated_candidate.abs() / 1.5 * 1.05).clamp_min(1e-5)
        scales.append(scale)
    commit = consolidator.consolidate(
        stacked_gradients,
        advantages,
        importance,
        scales,
        generator=torch.Generator(device=device.type).manual_seed(args.seed + 1),
    )
    _sync_cpu_evaluator(model, cpu_evaluation_model)
    after = _evaluate(
        cpu_evaluation_model, tokenizer, device=torch.device("cpu"),
        seed=evaluation_seed, episodes=args.eval_episodes,
    )

    reward_drop = baseline["mean_reward"] - after["mean_reward"]
    success_drop = baseline["success_rate"] - after["success_rate"]
    accepted = (
        after["mean_reward"] >= baseline["mean_reward"] - args.max_mean_reward_drop
        and after["success_rate"] >= baseline["success_rate"] - args.max_success_rate_drop
        and all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())
    )
    if not accepted:
        with torch.no_grad():
            for parameter, original in zip(action_parameters, before_parameters):
                parameter.copy_(original)

    fingerprint = hashlib.sha256(
        (sha256_file(source_path) + sha256_file(model_dir / "manifest.json")).encode("ascii")
    ).hexdigest()
    payload = {
        "format": "qz1-advanced-replay-checkpoint-v1",
        "architecture": model.ARCHITECTURE,
        "model_manifest_sha256": binding["model_package_manifest_sha256"],
        "model_parameter_count": model.parameter_count(trainable_only=False),
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "dataset_fingerprint": fingerprint,
        "step": int(source["episode"]),
        "model_state": model.state_dict(),
        "fisher_state": consolidator.state_dict(),
        "replay_state": replay.state_dict(),
        "source_gridworld_checkpoint_sha256": sha256_file(source_path),
        "baseline_metrics": baseline,
        "candidate_metrics": after,
        "accepted": accepted,
        "committed_elements": commit.committed_elements,
        "updated_elements": commit.updated_elements,
        "seed": args.seed,
    }
    checkpoint_digest = _atomic_torch_save(latest_path, payload)
    status = {
        "format": "qz1-advanced-replay-status-v1",
        "stage": "replay",
        "status": "completed" if accepted else "rejected",
        "step": int(source["episode"]),
        "best_checkpoint": "checkpoints/advanced/replay-best.pt" if accepted else None,
        "best_checkpoint_sha256": checkpoint_digest if accepted else None,
        "best_validation_accuracy": after["success_rate"] if accepted else None,
        "baseline_metrics": baseline,
        "candidate_metrics": after,
        "mean_reward_drop": reward_drop,
        "success_rate_drop": success_drop,
        "committed_elements": commit.committed_elements,
        "updated_elements": commit.updated_elements,
        "accepted": accepted,
        "model_manifest_sha256": binding["model_package_manifest_sha256"],
        "dataset_fingerprint": fingerprint,
        "device": str(device),
        "training_checkpoint_sha256": sha256_file(source_path),
    }
    _atomic_json(status_path, status)
    print(json.dumps(status, indent=2, sort_keys=True, allow_nan=False), flush=True)
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
