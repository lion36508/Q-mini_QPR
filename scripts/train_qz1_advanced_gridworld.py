#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train QZ1's action/value heads from the verified CPU-side GridWorld.

The simulator and bookkeeping run on CPU. Neural forward/backward, gradient
computation and optimizer updates require CUDA; CPU training fallback is disabled.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch
from torch.nn import functional as F

from qz1.advanced_brain_40m import load_qz1_advanced_package
from qz1.conversation_tokenizer import ByteConversationTokenizer, SPECIAL_TOKEN_IDS
from qz1.muon_5sym import Muon5Sym
from qz1.package_integrity import sha256_file
from qz1_simulation import GridWorldConfig, QZ1GridWorld
from qz1_training.workspace import verify_workspace_binding, workspace_file_path, ensure_workspace_directory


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


def _atomic_torch_save(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(_cpu_tree(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _make_optimizer(model, name: str, learning_rate: float, weight_decay: float):
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    muon_parameters = []
    adamw_parameters = []
    seen = set()
    for parameter_name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        is_embedding = "embedding" in parameter_name or "lm_head" in parameter_name
        if parameter.ndim == 2 and min(parameter.shape) >= 2 and not is_embedding:
            muon_parameters.append(parameter)
        else:
            adamw_parameters.append(parameter)
    groups = []
    if muon_parameters:
        groups.append({"params": muon_parameters, "kind": "muon"})
    if adamw_parameters:
        groups.append({"params": adamw_parameters, "kind": "adamw"})
    return Muon5Sym(
        groups,
        lr=learning_rate,
        weight_decay=weight_decay,
        momentum=0.95,
        betas=(0.9, 0.999),
    )


def _autocast_context(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    if torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cuda", dtype=torch.float16)


def _observation_tokens(tokenizer: ByteConversationTokenizer, observation: str, *, first: bool, device):
    prefix = [SPECIAL_TOKEN_IDS["bos"]] if first else [SPECIAL_TOKEN_IDS["user"]]
    ids = prefix + tokenizer.encode(observation)
    return torch.tensor([ids], dtype=torch.long, device=device)


def _sync_cpu_evaluator(training_model, evaluation_model) -> None:
    """Copy current policy weights to the CPU-only held-out evaluator."""
    state = {
        name: value.detach().to(device="cpu")
        if isinstance(value, torch.Tensor) else value
        for name, value in training_model.state_dict().items()
    }
    evaluation_model.load_state_dict(state, strict=True)
    evaluation_model.eval()


def _episode(model, env, tokenizer, *, device, seed: int, greedy: bool):
    observation, _ = env.reset(seed=seed)
    memory_state = model.initial_memory_state(1, device=device)
    log_probabilities = []
    entropies = []
    values = []
    rewards = []
    terminals = []
    latent_states = []
    actions = []
    first = True
    for _ in range(env.config.max_steps):
        input_ids = _observation_tokens(tokenizer, observation, first=first, device=device)
        first = False
        autocast = _autocast_context(device)
        with torch.no_grad() if greedy else nullcontext():
            with autocast:
                run = model.forward_with_memory_state(input_ids, memory_state)
                action_logits = run.output.environment_action_logits[0].float()
                value = run.output.environment_value[0].float()
            distribution = torch.distributions.Categorical(logits=action_logits)
            action_tensor = action_logits.argmax(dim=-1) if greedy else distribution.sample()
            action = int(action_tensor.item())
            if not greedy:
                log_probabilities.append(distribution.log_prob(action_tensor))
                entropies.append(distribution.entropy())
                values.append(value)
                latent_states.append(run.output.hidden_states[0, -1].detach())
                actions.append(action)
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        terminals.append(bool(terminated or truncated))
        memory_state = run.memory_state.detach()
        if terminated or truncated:
            break
    return {
        "log_probabilities": log_probabilities,
        "entropies": entropies,
        "values": values,
        "rewards": rewards,
        "terminals": terminals,
        "latent_states": latent_states,
        "actions": actions,
        "total_reward": float(sum(rewards)),
        "success": bool(env.position == env.goal),
        "steps": len(rewards),
    }


def _episode_loss(result, *, discount: float, entropy_weight: float, value_weight: float):
    returns = []
    running = 0.0
    for reward in reversed(result["rewards"]):
        running = reward + discount * running
        returns.append(running)
    returns.reverse()
    device = result["values"][0].device
    returns_tensor = torch.tensor(returns, dtype=torch.float32, device=device)
    values = torch.stack(result["values"])
    log_probs = torch.stack(result["log_probabilities"])
    entropies = torch.stack(result["entropies"])
    advantages = returns_tensor - values.detach()
    policy_loss = -(log_probs * advantages).mean()
    value_loss = F.smooth_l1_loss(values, returns_tensor)
    entropy = entropies.mean()
    total = policy_loss + value_weight * value_loss - entropy_weight * entropy
    return total, returns_tensor, values


def _select_device(requested: str) -> torch.device:
    if requested not in ("auto", "cuda"):
        raise ValueError(
            "neural training and gradient computation are GPU-only; CPU is reserved "
            "for data preparation, packaging, validation probes and inference"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU-only policy: CUDA is unavailable. Stop here; CPU training fallback is disabled."
        )
    return torch.device("cuda")



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda"), default="auto")
    parser.add_argument("--optimizer", choices=("muon5sym", "adamw"), default="muon5sym")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train-backbone", action="store_true",
                        help="also update the language/memory backbone; default freezes it")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for name in ("episodes", "save_every", "eval_every"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("learning_rate", "weight_decay", "discount", "entropy_weight", "value_weight"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite numeric")
    if args.learning_rate <= 0 or args.weight_decay < 0 or not 0 <= args.discount <= 1:
        raise ValueError("invalid optimizer or discount settings")
    if args.entropy_weight < 0 or args.value_weight < 0:
        raise ValueError("loss weights must be non-negative")

    model_dir = args.model_package.expanduser().resolve()
    training_dir = args.training_dir.expanduser().resolve()
    binding = verify_workspace_binding(training_dir, model_dir)
    training_config = json.loads(
        workspace_file_path(training_dir, "training_config.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(training_config, dict)
        or training_config.get("format") != "qz1-advanced-training-config-v1"
        or training_config.get("model_manifest_sha256") != binding["model_package_manifest_sha256"]
    ):
        raise ValueError("training workspace is not prepared for the exact advanced QZ1 package")

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    integration = manifest.get("advanced_integration")
    if (
        not isinstance(integration, dict)
        or not isinstance(integration.get("training_history"), list)
        or not any(
            isinstance(row, dict) and row.get("stage") == "conversation"
            for row in integration["training_history"]
        )
    ):
        raise ValueError(
            "GridWorld policy training requires the English conversation checkpoint to be promoted first"
        )

    device = _select_device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = load_qz1_advanced_package(str(model_dir), device=device)
    # Evaluation episodes run through a separate CPU copy. CUDA is reserved
    # for policy training forward/backward and optimizer updates.
    cpu_evaluation_model = load_qz1_advanced_package(str(model_dir), device="cpu")
    tokenizer = ByteConversationTokenizer.load(model_dir / "tokenizer.json")
    for parameter in model.parameters():
        parameter.requires_grad_(bool(args.train_backbone))
    for parameter in model.environment_action_head.parameters():
        parameter.requires_grad_(True)
    for parameter in model.environment_value_head.parameters():
        parameter.requires_grad_(True)
    optimizer = _make_optimizer(model, args.optimizer, args.learning_rate, args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(
        enabled=(device.type == "cuda" and not torch.cuda.is_bf16_supported())
    )

    checkpoints = ensure_workspace_directory(training_dir, "checkpoints/advanced")
    experiences = ensure_workspace_directory(training_dir, "experiences")
    checkpoint_path = checkpoints / "gridworld-latest.pt"
    replay_path = experiences / "gridworld-replay.pt"
    status_path = training_dir / "advanced_gridworld_status.json"
    start_episode = 0
    for path in (checkpoint_path, replay_path, status_path):
        if path.is_symlink():
            raise ValueError(f"GridWorld training artifact cannot be a symlink: {path}")
    if args.resume and any(path.exists() for path in (status_path, replay_path)) and not checkpoint_path.is_file():
        raise FileNotFoundError("GridWorld status/replay exists but the latest checkpoint is missing")
    if not args.resume and any(path.exists() for path in (checkpoint_path, replay_path, status_path)):
        raise FileExistsError("GridWorld training artifacts already exist; pass --resume to continue")
    if args.resume and checkpoint_path.is_file():
        if not status_path.is_file():
            raise FileNotFoundError("GridWorld resume requires its matching status file")
        saved_status = json.loads(status_path.read_text(encoding="utf-8"))
        if (
            not isinstance(saved_status, dict)
            or saved_status.get("format") != "qz1-advanced-gridworld-status-v1"
            or saved_status.get("checkpoint_sha256") != sha256_file(checkpoint_path)
        ):
            raise ValueError("GridWorld checkpoint hash/status validation failed")
        if replay_path.is_symlink() or not replay_path.is_file():
            raise FileNotFoundError("GridWorld resume requires the separately stored replay file")
        if saved_status.get("replay_sha256") != sha256_file(replay_path):
            raise ValueError("GridWorld replay hash/status validation failed")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("format") != "qz1-advanced-gridworld-training-v1"
            or payload.get("architecture") != model.ARCHITECTURE
            or payload.get("model_parameter_count") != model.parameter_count(trainable_only=False)
            or payload.get("model_manifest_sha256") != binding["model_package_manifest_sha256"]
            or payload.get("optimizer_name") != args.optimizer
            or payload.get("train_backbone") != args.train_backbone
        ):
            raise ValueError("advanced GridWorld checkpoint fingerprint mismatch")
        episode = payload.get("episode")
        if isinstance(episode, bool) or not isinstance(episode, int) or episode < 0:
            raise ValueError("GridWorld checkpoint episode counter is invalid")
        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        start_episode = episode
        replay_payload = payload.get("replay_state")
        if not isinstance(replay_payload, dict):
            raise ValueError("GridWorld checkpoint replay state is missing")
        model.load_replay_state_dict(replay_payload)

    env = QZ1GridWorld(GridWorldConfig())
    history = []
    model.train()
    for episode in range(start_episode, start_episode + args.episodes):
        optimizer.zero_grad(set_to_none=True)
        result = _episode(
            model, env, tokenizer, device=device,
            seed=args.seed + episode, greedy=False,
        )
        if not result["log_probabilities"]:
            raise RuntimeError("environment episode produced no trainable transitions")
        loss, returns, values = _episode_loss(
            result,
            discount=args.discount,
            entropy_weight=args.entropy_weight,
            value_weight=args.value_weight,
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("GridWorld policy loss became non-finite")
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0,
                error_if_nonfinite=True,
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()

        for index, latent in enumerate(result["latent_states"]):
            next_value = (
                float(values[index + 1].detach().cpu())
                if index + 1 < len(values) else 0.0
            )
            model.record_experience(
                latent.detach().cpu(),
                result["actions"][index],
                result["rewards"][index],
                float(values[index].detach().cpu()),
                next_value,
                terminal=result["terminals"][index],
            )

        record = {
            "episode": episode + 1,
            "reward": result["total_reward"],
            "success": result["success"],
            "steps": result["steps"],
            "loss": float(loss.detach().cpu()),
            "gradient_norm": float(torch.as_tensor(grad_norm).detach().cpu()),
        }
        history.append(record)
        if (episode + 1) % args.eval_every == 0:
            _sync_cpu_evaluator(model, cpu_evaluation_model)
            with torch.no_grad():
                evaluations = [
                    _episode(
                        cpu_evaluation_model, env, tokenizer,
                        device=torch.device("cpu"),
                        seed=args.seed + 1_000_000 + episode * 10 + index,
                        greedy=True,
                    )
                    for index in range(5)
                ]
            record["eval_mean_reward"] = sum(item["total_reward"] for item in evaluations) / len(evaluations)
            record["eval_success_rate"] = sum(item["success"] for item in evaluations) / len(evaluations)
        print(json.dumps(record, sort_keys=True), flush=True)

        completed = episode + 1
        if completed % args.save_every == 0 or completed == start_episode + args.episodes:
            checkpoint = {
                "format": "qz1-advanced-gridworld-training-v1",
                "architecture": model.ARCHITECTURE,
                "episode": completed,
                "model_parameter_count": model.parameter_count(trainable_only=False),
                "model_manifest_sha256": binding["model_package_manifest_sha256"],
                "optimizer_name": args.optimizer,
                "train_backbone": args.train_backbone,
                "optimizer_state": optimizer.state_dict(),
                "model_state": model.state_dict(),
                "replay_state": model.replay_state_dict(),
                "seed": args.seed,
                "history_tail": history[-100:],
            }
            _atomic_torch_save(checkpoint_path, checkpoint)
            replay_payload = model.replay_state_dict()
            _atomic_torch_save(replay_path, replay_payload)
            checkpoint_digest = sha256_file(checkpoint_path)
            replay_digest = sha256_file(replay_path)
            _atomic_json(status_path, {
                "format": "qz1-advanced-gridworld-status-v1",
                "architecture": model.ARCHITECTURE,
                "episode": completed,
                "device": str(device),
                "precision": (
                    "bfloat16-autocast" if device.type == "cuda" and torch.cuda.is_bf16_supported()
                    else "float16-autocast" if device.type == "cuda" else "float32"
                ),
                "optimizer": args.optimizer,
                "train_backbone": args.train_backbone,
                "checkpoint": "checkpoints/advanced/gridworld-latest.pt",
                "checkpoint_sha256": checkpoint_digest,
                "replay": "experiences/gridworld-replay.pt",
                "replay_sha256": replay_digest,
                "model_manifest_sha256": binding["model_package_manifest_sha256"],
                "training_started": True,
                "training_is_complete": completed == start_episode + args.episodes,
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
