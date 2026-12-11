# SPDX-License-Identifier: Apache-2.0
"""Chunked, truncated-BPTT language training over the separate QZ1 bridge."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from qmini.bridge.language_bridge import LanguageBridge
from qmini.core.interface import SensoryPacket
from qmini.core.qz1_brain import QZ1CognitiveBrain


_CHECKPOINT_FORMAT = "qmini-language-stage1-v1"


@dataclass(frozen=True)
class LanguageTrainStep:
    loss: float
    gradient_norm: float
    valid_targets: int
    chunks: int
    step: int


def _detach_tree(value):
    """Detach every tensor in a nested caller-owned recurrent-state structure."""
    if isinstance(value, Tensor):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(_detach_tree(item) for item in value)
    if isinstance(value, list):
        return [_detach_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: _detach_tree(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(**{
            item.name: _detach_tree(getattr(value, item.name))
            for item in fields(value)
        })
    return value


class LanguageBridgeTrainer:
    """Stage-1 next-token trainer with recurrent chunk carry and TBPTT.

    The text bridge remains a separate adapter; it is not imported by or
    attached to QZ1CognitiveBrain. This trainer connects the bridge to the
    Brain's returned latent sequence only for an explicitly selected language
    training run.

    Chunks are processed in chronological order. The recurrent memory state is
    passed to the next chunk and detached at each chunk boundary, truncating
    gradients while preserving the numerical state. The final logit in each
    chunk is trained against the first token of the next chunk, so chunk edges
    do not silently discard next-token targets.

    This first version requires dense, unpadded batches. Variable-length
    examples must be length-bucketed by the caller; a supplied valid_mask must
    be all true. Silently processing padding would contaminate recurrent state,
    so padding is rejected until the Brain has a row-wise state-freeze contract.

    Stage-1 guardrails: multi-pole, neuromodulatory, topological, and contact
    refinements must be disabled. Motor, next-vitals/observation, ACC,
    executive-policy, and ALU controller heads are frozen. The recurrent
    representation, sensory projection, and language bridge remain trainable.
    """

    def __init__(
        self,
        brain: QZ1CognitiveBrain,
        bridge: LanguageBridge,
        *,
        chunk_size: int = 128,
        learning_rate: float = 3.0e-4,
        weight_decay: float = 1.0e-2,
        max_grad_norm: float = 1.0,
    ) -> None:
        if not isinstance(brain, QZ1CognitiveBrain):
            raise TypeError("brain must be a QZ1CognitiveBrain")
        if not isinstance(bridge, LanguageBridge):
            raise TypeError("bridge must be a LanguageBridge")
        if brain.config.d_obs != bridge.d_obs or brain.model_dim != bridge.d_model:
            raise ValueError("Brain and LanguageBridge feature dimensions must match")
        if (
            brain.config.enable_multi_pole
            or brain.config.enable_neuromod
            or brain.config.enable_topological
            or brain.config.enable_contact_loop
        ):
            raise ValueError(
                "Stage 1 requires multi-pole, neuromodulatory, topological, "
                "and contact modules to be disabled"
            )
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        for value, name in (
            (learning_rate, "learning_rate"),
            (weight_decay, "weight_decay"),
            (max_grad_norm, "max_grad_norm"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if learning_rate <= 0.0 or weight_decay < 0.0 or max_grad_norm <= 0.0:
            raise ValueError("learning_rate/max_grad_norm must be positive and weight_decay non-negative")

        self.brain = brain
        self.bridge = bridge
        self.chunk_size = chunk_size
        self.max_grad_norm = float(max_grad_norm)
        self.step_count = 0

        # These heads do not contribute to the stage-1 language objective.
        # Freeze them explicitly so their random initial values are not trained
        # accidentally and optimizer state is not spent on unused parameters.
        for module in (
            brain.motor_head,
            brain.next_obs_head,
            brain.next_vitals_head,
            brain.vitals_stress_norm,
            brain.vitals_stress_head,
            brain.cognitive_controller,
            brain.conflict_monitor,
            brain.executive_policy,
            brain.cognitive_energy,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        brain.topology_residual_scale.requires_grad_(False)

        self._trainable_parameters = [
            parameter
            for module in (brain, bridge)
            for parameter in module.parameters()
            if parameter.requires_grad
        ]
        if not self._trainable_parameters:
            raise ValueError("Stage-1 trainer has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            self._trainable_parameters,
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )

    def _validate_batch(
        self,
        input_ids: Tensor,
        episode_reset: Optional[Tensor],
        valid_mask: Optional[Tensor],
    ) -> tuple[Tensor, Tensor, int]:
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch,time]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use int32 or int64 token IDs")
        if input_ids.shape[0] <= 0 or input_ids.shape[1] < 2:
            raise ValueError("input_ids requires a non-empty batch and at least two tokens")
        device = self.bridge.token_embedding.weight.device
        if input_ids.device != device or self.brain.motor_head.weight.device != device:
            raise ValueError("input_ids, Brain, and LanguageBridge must share a device")

        batch, time = input_ids.shape
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or tuple(valid_mask.shape) != (batch, time):
                raise ValueError("valid_mask must have shape [batch,time]")
            if valid_mask.dtype != torch.bool or valid_mask.device != device:
                raise TypeError("valid_mask must be boolean and share the model device")
            if not bool(valid_mask.all()):
                raise ValueError(
                    "Stage 1 does not accept padding; length-bucket examples "
                    "until every token is valid"
                )

        if episode_reset is None:
            reset = torch.zeros(batch, time, dtype=torch.bool, device=device)
        else:
            if not isinstance(episode_reset, Tensor) or tuple(episode_reset.shape) != (batch, time):
                raise ValueError("episode_reset must have shape [batch,time]")
            if episode_reset.dtype != torch.bool or episode_reset.device != device:
                raise TypeError("episode_reset must be boolean and share the model device")
            reset = episode_reset

        valid_target_count = int((~reset[:, 1:]).sum().item())
        if valid_target_count <= 0:
            raise ValueError("batch contains no within-episode next-token targets")
        return input_ids.to(dtype=torch.long), reset, valid_target_count

    def train_sequence(
        self,
        input_ids: Tensor,
        *,
        episode_reset: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,
    ) -> LanguageTrainStep:
        """Train one dense batch of concatenated conversations, chunk by chunk.

        episode_reset[b,t] marks the first token of a new conversation. The
        target at a reset position is excluded because it has no predecessor
        in the preceding conversation. The model state is reset before
        consuming that token.
        """
        tokens, reset, total_targets = self._validate_batch(
            input_ids, episode_reset, valid_mask
        )
        batch, time = tokens.shape
        self.brain.train()
        self.bridge.train()
        self.optimizer.zero_grad(set_to_none=True)

        memory_state = None
        accumulated_loss = 0.0
        chunk_count = 0
        try:
            for start in range(0, time, self.chunk_size):
                end = min(time, start + self.chunk_size)
                chunk_ids = tokens[:, start:end]
                chunk_obs = self.bridge.encode_text_to_obs(chunk_ids)
                chunk_time = end - start

                packet = SensoryPacket(
                    obs=chunk_obs,
                    prev_action=chunk_obs.new_zeros(
                        batch, chunk_time, self.brain.config.d_act
                    ),
                    vitals=chunk_obs.new_zeros(
                        batch, chunk_time, self.brain.config.d_vit
                    ),
                    alu_feedback=chunk_obs.new_zeros(
                        batch, chunk_time, self.brain.config.d_alu
                    ),
                    episode_reset=reset[:, start:end],
                )
                output = self.brain(packet, memory_state=memory_state)
                logits = self.bridge.decode_state_to_logits(output.latent_state)

                # Output at global position t predicts input_ids[t+1].
                # This includes the first token of the next chunk, while
                # excluding transitions whose target starts a new episode.
                prediction_count = min(end, time - 1) - start
                if prediction_count > 0:
                    targets = tokens[
                        :, start + 1 : start + prediction_count + 1
                    ]
                    target_is_valid = ~reset[
                        :, start + 1 : start + prediction_count + 1
                    ]
                    if bool(target_is_valid.any()):
                        selected_logits = logits[:, :prediction_count][target_is_valid]
                        selected_targets = targets[target_is_valid]
                        loss_sum = F.cross_entropy(
                            selected_logits,
                            selected_targets,
                            reduction="sum",
                        )
                        normalized_loss = loss_sum / float(total_targets)
                        if not bool(torch.isfinite(normalized_loss)):
                            raise FloatingPointError("language loss is non-finite")
                        normalized_loss.backward()
                        accumulated_loss += float(loss_sum.detach().cpu().item())

                # TBPTT: keep the recurrent values, cut their autograd history.
                memory_state = _detach_tree(output.memory_state)
                chunk_count += 1

            gradients = [
                parameter.grad
                for parameter in self._trainable_parameters
                if parameter.grad is not None
            ]
            if not gradients:
                raise RuntimeError("next-token objective produced no trainable gradients")
            if not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
                raise FloatingPointError("language objective produced a non-finite gradient")
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                self._trainable_parameters,
                max_norm=self.max_grad_norm,
                error_if_nonfinite=True,
            )
            self.optimizer.step()
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise

        self.step_count += 1
        return LanguageTrainStep(
            loss=accumulated_loss / float(total_targets),
            gradient_norm=float(gradient_norm.detach().cpu().item()),
            valid_targets=total_targets,
            chunks=chunk_count,
            step=self.step_count,
        )

    def save_checkpoint(
        self,
        path: str | os.PathLike[str],
        *,
        tokenizer_fingerprint: str,
        dataset_fingerprint: str,
    ) -> None:
        """Atomically save a trusted local checkpoint with strict data identity."""
        if not tokenizer_fingerprint or not dataset_fingerprint:
            raise ValueError("tokenizer and dataset fingerprints are required")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": _CHECKPOINT_FORMAT,
            "brain_config": asdict(self.brain.config),
            "bridge_config": {
                "vocab_size": self.bridge.vocab_size,
                "d_obs": self.bridge.d_obs,
                "d_model": self.bridge.d_model,
            },
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "dataset_fingerprint": dataset_fingerprint,
            "step": self.step_count,
            "brain_state": self.brain.state_dict(),
            "bridge_state": self.bridge.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        fd, temporary_name = tempfile.mkstemp(
            prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
        )
        os.close(fd)
        try:
            torch.save(payload, temporary_name)
            os.replace(temporary_name, target)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def load_checkpoint(
        self,
        path: str | os.PathLike[str],
        *,
        tokenizer_fingerprint: str,
        dataset_fingerprint: str,
    ) -> None:
        """Restore only a checkpoint matching model, tokenizer, and data."""
        if not tokenizer_fingerprint or not dataset_fingerprint:
            raise ValueError("tokenizer and dataset fingerprints are required")
        payload = torch.load(
            Path(path),
            map_location=self.bridge.token_embedding.weight.device,
            weights_only=True,
        )
        expected_bridge = {
            "vocab_size": self.bridge.vocab_size,
            "d_obs": self.bridge.d_obs,
            "d_model": self.bridge.d_model,
        }
        if not isinstance(payload, dict) or payload.get("format") != _CHECKPOINT_FORMAT:
            raise ValueError("unsupported language checkpoint format")
        if payload.get("brain_config") != asdict(self.brain.config):
            raise ValueError("Brain configuration mismatch")
        if payload.get("bridge_config") != expected_bridge:
            raise ValueError("LanguageBridge configuration mismatch")
        if payload.get("tokenizer_fingerprint") != tokenizer_fingerprint:
            raise ValueError("tokenizer fingerprint mismatch")
        if payload.get("dataset_fingerprint") != dataset_fingerprint:
            raise ValueError("dataset fingerprint mismatch")
        step = payload.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("checkpoint step is invalid")

        self.brain.load_state_dict(payload["brain_state"], strict=True)
        self.bridge.load_state_dict(payload["bridge_state"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.step_count = step
