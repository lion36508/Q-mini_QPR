#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GPU-first verified THINK/CALL_ALU/EMIT trace training for the advanced QZ1 Brain.

The independent trace verifier executes every ALU operation before training.
The frozen language/recurrent backbone is left unchanged by default; only the
controller and exact-number feedback encoder are optimized. Verified ALU
results are teacher-forced into the same advanced conversation memory state.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from torch import Tensor
from torch.nn import functional as F

from qz1.advanced_brain_40m import (
    QZ1AdvancedBrain40M,
    QZ1AdvancedMemoryState,
    load_qz1_advanced_package,
)
from qz1.brain_memory_40m import QZ1BrainMemoryState
from qz1.conversation_tokenizer import ByteConversationTokenizer
from qz1.muon_5sym import Muon5Sym
from qz1.package_integrity import sha256_file
from qz1_training.alu_traces import IGNORE_INDEX, VerifiedCognitiveTrace
from qz1_training.workspace import (
    ensure_workspace_directory,
    verify_workspace_binding,
    workspace_file_path,
)
from train_qz1_40m_cognitive_traces import _read_traces
from qz1_training.cognitive_audit import resolve_trace_dataset


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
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


def _cpu_tree(value):
    if isinstance(value, Tensor):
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


def _precision(device: torch.device, name: str):
    if device.type != "cuda":
        if name not in ("auto", "fp32"):
            raise ValueError("BF16/FP16 autocast is currently enabled only on CUDA")
        return "float32", None
    if name == "auto":
        if torch.cuda.is_bf16_supported():
            return "bfloat16", torch.bfloat16
        return "float16", torch.float16
    if name == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA device does not support BF16")
        return "bfloat16", torch.bfloat16
    if name == "fp16":
        return "float16", torch.float16
    if name == "fp32":
        return "float32", None
    raise ValueError("precision must be auto, bf16, fp16 or fp32")


def _autocast(device: torch.device, dtype):
    if device.type != "cuda" or dtype is None:
        return nullcontext()
    return torch.autocast("cuda", dtype=dtype)


def _optimizer(parameters, name: str, lr: float, weight_decay: float):
    selected = [parameter for parameter in parameters if parameter.requires_grad]
    if not selected:
        raise ValueError("no cognitive parameters are trainable")
    if name == "adamw":
        return torch.optim.AdamW(selected, lr=lr, weight_decay=weight_decay)
    matrix = [p for p in selected if p.ndim == 2 and min(p.shape) >= 2]
    other = [p for p in selected if not (p.ndim == 2 and min(p.shape) >= 2)]
    groups = []
    if matrix:
        groups.append({"params": matrix, "kind": "muon"})
    if other:
        groups.append({"params": other, "kind": "adamw"})
    return Muon5Sym(
        groups, lr=lr, weight_decay=weight_decay,
        momentum=0.95, betas=(0.9, 0.999),
    )


def _forward_trace(
    model: QZ1AdvancedBrain40M,
    trace: VerifiedCognitiveTrace,
    *,
    device: torch.device,
    precision_dtype,
):
    ids = torch.tensor(trace.input_ids, dtype=torch.long, device=device).unsqueeze(0)
    state = model.initial_memory_state(1, device=device)
    outputs = []
    start = 0
    for event in trace.alu_events:
        if isinstance(event.result, bool):
            raise ValueError(
                "boolean ALU result cannot be fed into the current exact-number encoder"
            )
        end = event.position + 1
        if end <= start:
            raise ValueError("verified ALU events are not in strict chronological order")
        with _autocast(device, precision_dtype):
            run = model.forward_with_memory_state(ids[:, start:end], state)
        outputs.append(run.output)
        state = run.memory_state
        _, injected = model.base.inject_exact_result(
            [event.result],
            initial_states=state.base_state.layer_states,
        )
        base_state = QZ1BrainMemoryState(
            format=state.base_state.format,
            batch_size=1,
            layer_states=tuple(injected),
            model_fingerprint=state.base_state.model_fingerprint,
        )
        state = QZ1AdvancedMemoryState(
            base_state=base_state,
            sparse_state=state.sparse_state,
            powerlaw_state=state.powerlaw_state,
            hopfield_state=state.hopfield_state,
            step=state.step,
            byte_tail=state.byte_tail,
        )
        start = end
    if start < ids.shape[1]:
        with _autocast(device, precision_dtype):
            run = model.forward_with_memory_state(ids[:, start:], state)
        outputs.append(run.output)
    if not outputs:
        raise ValueError("verified trace produced no model output")
    return outputs


def _trace_loss(
    outputs,
    trace: VerifiedCognitiveTrace,
    *,
    device: torch.device,
    language_weight: float,
    planner_weight: float = 0.0,
):
    controls = [item.control for item in outputs]
    action_logits = torch.cat([item.action_logits for item in controls], dim=1)
    opcode_logits = torch.cat([item.opcode_logits for item in controls], dim=1)
    src1_logits = torch.cat([item.src1_logits for item in controls], dim=1)
    src2_logits = torch.cat([item.src2_logits for item in controls], dim=1)
    dst_logits = torch.cat([item.dst_logits for item in controls], dim=1)
    logits_by_name = {
        "action": action_logits,
        "opcode": opcode_logits,
        "src1": src1_logits,
        "src2": src2_logits,
        "dst": dst_logits,
    }
    targets_by_name = {
        "action": trace.action_targets,
        "opcode": trace.opcode_targets,
        "src1": trace.src1_targets,
        "src2": trace.src2_targets,
        "dst": trace.dst_targets,
    }
    losses = {}
    metrics = {}
    for name, logits in logits_by_name.items():
        target = torch.tensor(targets_by_name[name], dtype=torch.long, device=device).unsqueeze(0)
        valid = target.ne(IGNORE_INDEX)
        if bool(valid.any()):
            losses[name] = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                target.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            metrics[f"{name}_count"] = int(valid.sum().item())
            metrics[f"{name}_correct"] = int(
                (logits.argmax(dim=-1).eq(target) & valid).sum().item()
            )
        else:
            losses[name] = logits.sum() * 0.0
            metrics[f"{name}_count"] = 0
            metrics[f"{name}_correct"] = 0
    language_logits = torch.cat([item.logits for item in outputs], dim=1)
    language_targets = torch.tensor(
        trace.language_labels, dtype=torch.long, device=device
    ).unsqueeze(0)[:, 1:]
    if bool(language_targets.ne(IGNORE_INDEX).any()):
        language_loss = F.cross_entropy(
            language_logits[:, :-1, :].float().contiguous().reshape(-1, language_logits.shape[-1]),
            language_targets.reshape(-1),
            ignore_index=IGNORE_INDEX,
        )
    else:
        language_loss = language_logits.sum() * 0.0
    action_total = losses["action"] + losses["opcode"] + losses["src1"] + losses["src2"] + losses["dst"]
    if planner_weight > 0:
        if len(outputs) < 2:
            raise ValueError("planner prediction requires a prefix and a later trace segment")
        future_target = outputs[-1].hidden_states[:, -1, :].detach().float()
        planner_predictions = [
            item.plan.plan_state.float() for item in outputs[:-1]
        ]
        planner_loss = torch.stack([
            F.smooth_l1_loss(prediction, future_target.expand_as(prediction))
            for prediction in planner_predictions
        ]).mean()
        planner_cosine = torch.stack([
            F.cosine_similarity(prediction, future_target, dim=-1).mean()
            for prediction in planner_predictions
        ]).mean()
    else:
        planner_loss = outputs[-1].hidden_states.sum() * 0.0
        planner_cosine = planner_loss.detach()
    total = (
        action_total
        + language_weight * language_loss
        + planner_weight * planner_loss
    )
    metrics["action_loss"] = float(losses["action"].detach().cpu())
    metrics["opcode_loss"] = float(losses["opcode"].detach().cpu())
    metrics["register_loss"] = float((losses["src1"] + losses["src2"] + losses["dst"]).detach().cpu())
    metrics["language_loss"] = float(language_loss.detach().cpu())
    metrics["planner_prediction_loss"] = float(planner_loss.detach().cpu())
    metrics["planner_prediction_cosine"] = float(planner_cosine.detach().cpu())
    metrics["supervised_actions"] = metrics["action_count"]
    metrics["verified_alu_calls"] = len(trace.alu_events)
    metrics["trace_fingerprint"] = trace.fingerprint
    return total, metrics


def _validate_resume_budget(
    *,
    step: int,
    max_steps: int,
    status: str,
) -> None:
    """Prevent a capped, incomplete cognitive run from being marked completed."""
    if (
        isinstance(step, bool) or not isinstance(step, int) or step < 0
        or isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0
    ):
        raise ValueError("resume step and max_steps must be non-negative integers")
    if status not in ("training_in_progress", "completed"):
        raise ValueError("cognitive resume status is not valid")
    if status == "training_in_progress" and max_steps > 0 and step >= max_steps:
        raise ValueError(
            f"cognitive max_steps target {max_steps} was already reached at step {step}; "
            "increase --max-steps or use 0 to finish the remaining epochs"
        )


def _validation_selection_score(
    metrics: dict[str, object],
    *,
    planner_enabled: bool,
    planner_weight: float,
) -> float:
    """Select cognitive checkpoints using controller accuracy and optional planner loss."""
    accuracy = metrics.get("macro_field_accuracy")
    if (
        isinstance(accuracy, bool)
        or not isinstance(accuracy, (int, float))
        or not math.isfinite(float(accuracy))
        or not 0.0 <= float(accuracy) <= 1.0
    ):
        raise ValueError("validation macro_field_accuracy must be finite in [0,1]")
    score = float(accuracy)
    if planner_enabled:
        planner_loss = metrics.get("mean_planner_prediction_loss")
        if (
            isinstance(planner_loss, bool)
            or not isinstance(planner_loss, (int, float))
            or not math.isfinite(float(planner_loss))
            or float(planner_loss) < 0.0
        ):
            raise ValueError("planner validation loss must be finite and non-negative")
        if (
            isinstance(planner_weight, bool)
            or not isinstance(planner_weight, (int, float))
            or not math.isfinite(float(planner_weight))
            or float(planner_weight) <= 0.0
        ):
            raise ValueError("planner selection weight must be finite and positive")
        score -= float(planner_weight) * float(planner_loss)
    return score


def _sync_cpu_evaluator(training_model, evaluation_model) -> None:
    """Copy current trained weights into the CPU-only validation model."""
    state = {
        name: value.detach().to(device="cpu")
        if isinstance(value, Tensor) else value
        for name, value in training_model.state_dict().items()
    }
    evaluation_model.load_state_dict(state, strict=True)
    evaluation_model.eval()


@torch.no_grad()
def _evaluate(
    model, traces, *, device, precision_dtype, language_weight,
    planner_weight: float = 0.0,
):
    was_training = model.training
    model.eval()
    totals = {}
    loss_sum = 0.0
    try:
        for trace in traces:
            outputs = _forward_trace(
                model, trace, device=device, precision_dtype=precision_dtype
            )
            loss, metrics = _trace_loss(
                outputs, trace, device=device, language_weight=language_weight,
                planner_weight=planner_weight,
            )
            loss_sum += float(loss.detach().cpu())
            for name in ("action", "opcode", "src1", "src2", "dst"):
                for key in (f"{name}_count", f"{name}_correct"):
                    totals[key] = totals.get(key, 0) + metrics[key]
            for key in ("planner_prediction_loss", "planner_prediction_cosine"):
                totals[key] = totals.get(key, 0.0) + metrics[key]
    finally:
        model.train(was_training)
    fields = {}
    correct_total = 0
    count_total = 0
    for name in ("action", "opcode", "src1", "src2", "dst"):
        count = totals.get(f"{name}_count", 0)
        correct = totals.get(f"{name}_correct", 0)
        fields[f"{name}_accuracy"] = correct / count if count else None
        fields[f"{name}_count"] = count
        fields[f"{name}_correct"] = correct
        correct_total += correct
        count_total += count
    if count_total == 0:
        raise ValueError("cognitive validation traces contain no controller labels")
    fields["macro_field_accuracy"] = correct_total / count_total
    fields["mean_trace_loss"] = loss_sum / len(traces)
    fields["mean_planner_prediction_loss"] = (
        totals.get("planner_prediction_loss", 0.0) / len(traces)
    )
    fields["mean_planner_prediction_cosine"] = (
        totals.get("planner_prediction_cosine", 0.0) / len(traces)
    )
    fields["validation_traces"] = len(traces)
    return fields


def _dataset_fingerprint(train_sha: str, validation_sha: str, tokenizer: str, params: dict[str, object]):
    payload = {
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "tokenizer_fingerprint": tokenizer,
        "training_config": params,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--train-jsonl", default="qz1-cognitive-train.jsonl")
    parser.add_argument("--validation-jsonl", default="qz1-cognitive-validation.jsonl")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--optimizer", choices=("muon5sym", "adamw"), default="adamw")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means no step limit")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--language-loss-weight", type=float, default=0.0)
    parser.add_argument("--train-planner", action="store_true",
                        help="train the bounded means-ends planner using future-state prediction on verified traces")
    parser.add_argument("--planner-loss-weight", type=float, default=0.0)
    parser.add_argument("--max-trace-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=8841)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--train-backbone", action="store_true")
    args = parser.parse_args()

    for name in ("epochs", "save_every", "eval_every", "max_trace_tokens"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(args.max_steps, bool) or not isinstance(args.max_steps, int) or args.max_steps < 0:
        raise ValueError("max_steps must be a non-negative integer")
    for name in ("learning_rate", "weight_decay", "language_loss_weight", "planner_loss_weight"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite numeric")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.language_loss_weight < 0 or args.planner_loss_weight < 0:
        raise ValueError("invalid optimizer/loss settings")
    if args.train_planner and args.planner_loss_weight <= 0:
        raise ValueError("--train-planner requires a positive --planner-loss-weight")
    if not args.train_planner and args.planner_loss_weight > 0:
        raise ValueError("--planner-loss-weight requires --train-planner")
    if args.train_backbone and args.language_loss_weight <= 0:
        raise ValueError("--train-backbone requires a positive language-loss weight")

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
        raise ValueError("training workspace is not bound to the advanced QZ1 package")

    device = _select_device(args.device)
    precision_name, precision_dtype = _precision(device, args.precision)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    integration = manifest.get("advanced_integration")
    promoted_history = (
        integration.get("training_history", [])
        if isinstance(integration, dict) else []
    )
    if (
        not isinstance(integration, dict)
        or integration.get("training_status") != "trained"
        or not isinstance(promoted_history, list)
        or not any(
            isinstance(row, dict) and row.get("stage") == "conversation"
            for row in promoted_history
        )
    ):
        raise ValueError(
            "verified English conversation fine-tuning must be promoted before cognitive trace training"
        )
    model = load_qz1_advanced_package(str(model_dir), device=device)
    # Only neural training/gradient updates use CUDA. Held-out trace
    # verification and model evaluation run on this CPU copy.
    cpu_evaluation_model = load_qz1_advanced_package(str(model_dir), device="cpu")
    tokenizer = ByteConversationTokenizer.load(model_dir / "tokenizer.json")
    train_path, train_sha = resolve_trace_dataset(
        training_dir, args.train_jsonl, expected_split="cognitive_train"
    )
    validation_path, validation_sha = resolve_trace_dataset(
        training_dir, args.validation_jsonl, expected_split="cognitive_validation"
    )
    if train_sha == validation_sha:
        raise ValueError("cognitive train and validation trace files must be distinct")
    train_traces, train_ids = _read_traces(
        train_path, vocab_size=model.base.config.vocab_size,
        register_count=model.base.config.register_count,
        max_tokens=args.max_trace_tokens,
    )
    validation_traces, validation_ids = _read_traces(
        validation_path, vocab_size=model.base.config.vocab_size,
        register_count=model.base.config.register_count,
        max_tokens=args.max_trace_tokens,
    )
    if train_ids.intersection(validation_ids):
        raise ValueError("cognitive train and validation traces overlap")
    if not any(trace.alu_events for trace in train_traces):
        raise ValueError("cognitive training split must contain verified CALL_ALU traces")
    if not any(trace.alu_events for trace in validation_traces):
        raise ValueError("cognitive validation split must contain verified CALL_ALU traces")
    if len(train_traces) < 2 or len(validation_traces) < 1:
        raise ValueError("cognitive training requires at least two train traces and one validation trace")

    dataset_params = {
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "language_loss_weight": args.language_loss_weight,
        "train_backbone": args.train_backbone,
        "train_planner": args.train_planner,
        "planner_loss_weight": args.planner_loss_weight,
        "precision": precision_name,
        "max_trace_tokens": args.max_trace_tokens,
    }
    dataset_fp = _dataset_fingerprint(
        train_sha, validation_sha, tokenizer.fingerprint, dataset_params
    )

    # Freeze the language/memory path by default and train only controller and
    # the exact-number feedback encoder. Full-backbone tuning must be explicit.
    for parameter in model.parameters():
        parameter.requires_grad_(bool(args.train_backbone))
    for parameter in model.base.controller.parameters():
        parameter.requires_grad_(True)
    for parameter in model.base.number_encoder.parameters():
        parameter.requires_grad_(True)
    if args.train_planner:
        for parameter in model.planner.parameters():
            parameter.requires_grad_(True)
        model.planner_gate.requires_grad_(True)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    if not trainable_parameters:
        raise ValueError("no cognitive parameters selected for training")
    optimizer = _optimizer(
        trainable_parameters, args.optimizer,
        args.learning_rate, args.weight_decay,
    )
    use_scaler = device.type == "cuda" and precision_dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    checkpoint_dir = ensure_workspace_directory(training_dir, "checkpoints/advanced")
    report_dir = ensure_workspace_directory(training_dir, "reports/advanced")
    latest_path = checkpoint_dir / "cognitive-latest.pt"
    best_path = checkpoint_dir / "cognitive-best.pt"
    status_path = workspace_file_path(training_dir, "advanced_cognitive_status.json")
    report_path = report_dir / "cognitive-metrics.jsonl"
    epoch = 0
    trace_index = 0
    step = 0
    best_accuracy = -1.0
    best_selection_score = None
    best_planner_loss = None

    if latest_path.is_symlink() or best_path.is_symlink() or report_path.is_symlink():
        raise ValueError("cognitive checkpoint and report targets cannot be symlinks")
    if status_path.is_symlink():
        raise ValueError("cognitive status target cannot be a symlink")
    if not args.resume and any(path.exists() for path in (latest_path, best_path, status_path)):
        raise FileExistsError("cognitive checkpoints already exist; pass --resume to continue this run")
    if args.resume and status_path.exists() and not latest_path.is_file():
        raise FileNotFoundError(
            "cognitive status exists but its matching latest checkpoint is missing"
        )
    if args.resume and latest_path.is_file():
        if not status_path.is_file():
            raise ValueError("cognitive resume requires real checkpoint and status files")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("format") != "qz1-advanced-cognitive-status-v1":
            raise ValueError("cognitive status format is invalid")
        if status.get("latest_checkpoint_sha256") != sha256_file(latest_path):
            raise ValueError("cognitive checkpoint SHA-256 mismatch")
        checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True)
        expected = {
            "format": "qz1-advanced-cognitive-checkpoint-v1",
            "architecture": model.ARCHITECTURE,
            "model_manifest_sha256": binding["model_package_manifest_sha256"],
            "model_parameter_count": model.parameter_count(trainable_only=False),
            "dataset_fingerprint": dataset_fp,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "optimizer": args.optimizer,
            "train_backbone": args.train_backbone,
            "train_planner": args.train_planner,
            "planner_loss_weight": args.planner_loss_weight,
        }
        for key, value in expected.items():
            if checkpoint.get(key) != value:
                raise ValueError(f"cognitive checkpoint identity mismatch: {key}")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scaler.is_enabled() and isinstance(checkpoint.get("scaler_state"), dict):
            scaler.load_state_dict(checkpoint["scaler_state"])
        for field in ("step", "epoch", "trace_index"):
            value = checkpoint.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"cognitive checkpoint {field} is invalid")
        step = checkpoint["step"]
        epoch = checkpoint["epoch"]
        trace_index = checkpoint["trace_index"]
        saved_best = checkpoint.get("best_validation_accuracy", -1.0)
        if isinstance(saved_best, bool) or not isinstance(saved_best, (int, float)) or not math.isfinite(float(saved_best)) or not -1.0 <= float(saved_best) <= 1.0:
            raise ValueError("cognitive checkpoint best validation accuracy is invalid")
        best_accuracy = float(saved_best)
        saved_selection_score = checkpoint.get(
            "best_validation_selection_score",
            best_accuracy if best_accuracy >= 0.0 else None,
        )
        if saved_selection_score is not None and (
            isinstance(saved_selection_score, bool)
            or not isinstance(saved_selection_score, (int, float))
            or not math.isfinite(float(saved_selection_score))
        ):
            raise ValueError("cognitive checkpoint best selection score is invalid")
        best_selection_score = (
            float(saved_selection_score)
            if saved_selection_score is not None else None
        )
        saved_planner_loss = checkpoint.get("best_validation_planner_prediction_loss")
        if saved_planner_loss is not None and (
            isinstance(saved_planner_loss, bool)
            or not isinstance(saved_planner_loss, (int, float))
            or not math.isfinite(float(saved_planner_loss))
            or float(saved_planner_loss) < 0.0
        ):
            raise ValueError("cognitive checkpoint best planner loss is invalid")
        best_planner_loss = (
            float(saved_planner_loss)
            if saved_planner_loss is not None else None
        )
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng"):
            if len(checkpoint["cuda_rng"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([item.cpu() for item in checkpoint["cuda_rng"]])
        if not 0 <= epoch <= args.epochs or not 0 <= trace_index <= len(train_traces):
            raise ValueError("cognitive checkpoint cursor is out of range")
        _validate_resume_budget(
            step=step,
            max_steps=args.max_steps,
            status=status.get("status"),
        )
    elif args.resume and status_path.exists():
        raise ValueError("cognitive status exists but latest checkpoint is missing")

    history = []
    model.train()
    while epoch < args.epochs and (args.max_steps == 0 or step < args.max_steps):
        for index in range(trace_index, len(train_traces)):
            trace = train_traces[index]
            optimizer.zero_grad(set_to_none=True)
            outputs = _forward_trace(
                model, trace, device=device, precision_dtype=precision_dtype
            )
            loss, metrics = _trace_loss(
                outputs, trace, device=device,
                language_weight=args.language_loss_weight,
                planner_weight=args.planner_loss_weight if args.train_planner else 0.0,
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("advanced cognitive loss is non-finite")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, 1.0, error_if_nonfinite=True
            )
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            step += 1
            trace_index = index + 1
            record = {
                "stage": "cognitive",
                "epoch": epoch + 1,
                "step": step,
                "loss": float(loss.detach().cpu()),
                "gradient_norm": float(torch.as_tensor(grad_norm).detach().cpu()),
                "device": str(device),
                "precision": precision_name,
                **metrics,
            }
            print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)
            history.append(record)

            def save_checkpoint(
                kind: str,
                validation_accuracy: float,
                selection_score: float | None,
                planner_loss: float | None,
            ):
                payload = {
                    "format": "qz1-advanced-cognitive-checkpoint-v1",
                    "architecture": model.ARCHITECTURE,
                    "model_manifest_sha256": binding["model_package_manifest_sha256"],
                    "model_parameter_count": model.parameter_count(trainable_only=False),
                    "dataset_fingerprint": dataset_fp,
                    "tokenizer_fingerprint": tokenizer.fingerprint,
                    "optimizer": args.optimizer,
                    "train_backbone": args.train_backbone,
                    "train_planner": args.train_planner,
                    "planner_loss_weight": args.planner_loss_weight,
                    "step": step,
                    "epoch": epoch,
                    "trace_index": trace_index,
                    "best_validation_accuracy": validation_accuracy,
                    "best_validation_selection_score": selection_score,
                    "best_validation_planner_prediction_loss": planner_loss,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                }
                path = latest_path if kind == "latest" else best_path
                return _atomic_torch_save(path, payload)

            if step % args.eval_every == 0 or trace_index == len(train_traces):
                _sync_cpu_evaluator(model, cpu_evaluation_model)
                validation = _evaluate(
                    cpu_evaluation_model, validation_traces,
                    device=torch.device("cpu"), precision_dtype=None,
                    language_weight=args.language_loss_weight,
                    planner_weight=args.planner_loss_weight if args.train_planner else 0.0,
                )
                accuracy = float(validation["macro_field_accuracy"])
                planner_validation_loss = float(
                    validation["mean_planner_prediction_loss"]
                )
                selection_score = _validation_selection_score(
                    validation,
                    planner_enabled=args.train_planner,
                    planner_weight=args.planner_loss_weight,
                ) if args.train_planner else accuracy
                improved = (
                    best_selection_score is None
                    or selection_score > best_selection_score
                )
                if improved:
                    best_accuracy = accuracy
                    best_selection_score = selection_score
                    best_planner_loss = (
                        planner_validation_loss if args.train_planner else None
                    )
                    best_digest = save_checkpoint(
                        "best",
                        best_accuracy,
                        best_selection_score,
                        best_planner_loss,
                    )
                validation_record = {
                    "epoch": epoch + 1,
                    "step": step,
                    "macro_field_accuracy": accuracy,
                    "checkpoint_selection_score": selection_score,
                    **validation,
                    "new_best": improved,
                }
                if report_path.is_symlink():
                    raise ValueError("cognitive validation report cannot be a symlink")
                with report_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(validation_record, sort_keys=True, allow_nan=False) + "\n")
            if step % args.save_every == 0 or trace_index == len(train_traces) or (
                args.max_steps and step >= args.max_steps
            ):
                digest = save_checkpoint(
                    "latest", best_accuracy,
                    best_selection_score, best_planner_loss,
                )
                _atomic_json(status_path, {
                    "format": "qz1-advanced-cognitive-status-v1",
                    "stage": "cognitive",
                    "status": "completed" if trace_index == len(train_traces) and epoch + 1 == args.epochs else "training_in_progress",
                    "step": step,
                    "epoch": epoch,
                    "trace_index": trace_index,
                    "latest_checkpoint": "checkpoints/advanced/cognitive-latest.pt",
                    "latest_checkpoint_sha256": digest,
                    "best_checkpoint": "checkpoints/advanced/cognitive-best.pt" if best_accuracy >= 0 else None,
                    "best_checkpoint_sha256": sha256_file(best_path) if best_path.is_file() else None,
                    "best_validation_accuracy": best_accuracy if best_accuracy >= 0 else None,
                    "best_validation_selection_score": best_selection_score,
                    "best_validation_planner_prediction_loss": best_planner_loss,
                    "model_manifest_sha256": binding["model_package_manifest_sha256"],
                    "dataset_fingerprint": dataset_fp,
                    "device": str(device),
                    "precision": precision_name,
                    "optimizer": args.optimizer,
                })
            if args.max_steps and step >= args.max_steps:
                return 0
        epoch += 1
        trace_index = 0

    if step <= 0:
        raise ValueError("no advanced cognitive trace steps were completed")
    if not status_path.is_file() or json.loads(status_path.read_text(encoding="utf-8")).get("status") != "completed":
        digest = _atomic_torch_save(latest_path, {
            "format": "qz1-advanced-cognitive-checkpoint-v1",
            "architecture": model.ARCHITECTURE,
            "model_manifest_sha256": binding["model_package_manifest_sha256"],
            "model_parameter_count": model.parameter_count(trainable_only=False),
            "dataset_fingerprint": dataset_fp,
            "tokenizer_fingerprint": tokenizer.fingerprint,
            "optimizer": args.optimizer,
            "train_backbone": args.train_backbone,
            "train_planner": args.train_planner,
            "planner_loss_weight": args.planner_loss_weight,
            "step": step,
            "epoch": epoch,
            "trace_index": 0,
            "best_validation_accuracy": best_accuracy,
            "best_validation_selection_score": best_selection_score,
            "best_validation_planner_prediction_loss": best_planner_loss,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        })
        _atomic_json(status_path, {
            "format": "qz1-advanced-cognitive-status-v1",
            "stage": "cognitive",
            "status": "completed",
            "step": step,
            "epoch": epoch,
            "trace_index": 0,
            "latest_checkpoint": "checkpoints/advanced/cognitive-latest.pt",
            "latest_checkpoint_sha256": digest,
            "best_checkpoint": "checkpoints/advanced/cognitive-best.pt" if best_accuracy >= 0 else None,
            "best_checkpoint_sha256": sha256_file(best_path) if best_path.is_file() else None,
            "best_validation_accuracy": best_accuracy if best_accuracy >= 0 else None,
            "best_validation_selection_score": best_selection_score,
            "best_validation_planner_prediction_loss": best_planner_loss,
            "model_manifest_sha256": binding["model_package_manifest_sha256"],
            "dataset_fingerprint": dataset_fp,
            "device": str(device),
            "precision": precision_name,
            "optimizer": args.optimizer,
        })
    print(json.dumps({
        "status": "completed",
        "stage": "cognitive",
        "steps": step,
        "best_validation_accuracy": best_accuracy,
        "best_validation_selection_score": best_selection_score,
        "best_validation_planner_prediction_loss": best_planner_loss,
        "latest_checkpoint": str(latest_path),
        "best_checkpoint": str(best_path) if best_path.is_file() else None,
        "model_package_unchanged": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
