# SPDX-License-Identifier: Apache-2.0
"""Integrated QZ1 40M brain with episodic, sparse, multi-timescale and planning memory.

The original 39,989,240-parameter Brain is retained as a submodule. This
wrapper adds trainable memory/planning adapters and caller-owned runtime state;
it never edits the original Brain weights during construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .brain_memory_40m import QZ1BrainMemory40M, QZ1BrainMemoryState
from .conflict_monitor import ACCConflictMonitor, ACCConflictOutput
from .means_ends_planner import BidirectionalMeansEndsPlanner, BidirectionalPlanOutput
from .memory.hopfield import HopfieldCache, HopfieldCacheState
from .powerlaw_memory import PowerLawMultiPoleMemory
from .sparse_bank_memory import SparseBankDeltaMemory
from .swr_replay import HippocampalReverseSWRReplay


IGNORE_INDEX = -100


class CausalBytePatchEncoder(nn.Module):
    """Encode the four preceding UTF-8 bytes as a causal local patch feature.

    This preserves the original 272-token vocabulary and sequence alignment.
    It adds local byte-pattern features but does not claim a 4x token-count
    reduction; lossless byte-patch tokenization is a separate future format.
    """

    def __init__(self, model_dim: int, *, vocab_size: int = 272, byte_dim: int = 64) -> None:
        super().__init__()
        if model_dim <= 0 or vocab_size < 256 or byte_dim <= 0:
            raise ValueError("invalid byte-patch dimensions")
        self.model_dim = model_dim
        self.vocab_size = vocab_size
        self.byte_dim = byte_dim
        self.byte_embedding = nn.Embedding(
            vocab_size + 1, byte_dim, padding_idx=vocab_size
        )
        self.projection = nn.Linear(4 * byte_dim, model_dim, bias=False)
        self.norm = nn.LayerNorm(model_dim)

    def forward(
        self,
        input_ids: Tensor,
        previous_tokens: Optional[Tensor] = None,
        *,
        valid_mask: Optional[Tensor] = None,
        return_state: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must be integer token IDs")
        if input_ids.numel() and (
            int(input_ids.min().item()) < 0
            or int(input_ids.max().item()) >= self.vocab_size
        ):
            raise ValueError("input_ids contain an out-of-vocabulary token")
        batch, time = input_ids.shape
        if valid_mask is None:
            mask = torch.ones(
                (batch, time), dtype=torch.bool, device=input_ids.device
            )
        else:
            if (
                not isinstance(valid_mask, Tensor)
                or tuple(valid_mask.shape) != (batch, time)
                or valid_mask.dtype != torch.bool
                or valid_mask.device != input_ids.device
            ):
                raise ValueError("valid_mask must be boolean [batch,time] on the input device")
            lengths = valid_mask.to(torch.long).sum(dim=1)
            expected = (
                torch.arange(time, device=input_ids.device).unsqueeze(0)
                < lengths.unsqueeze(1)
            )
            if not torch.equal(valid_mask, expected):
                raise ValueError("valid_mask must describe contiguous right-padding only")
            mask = valid_mask
        lengths = mask.to(torch.long).sum(dim=1)
        if previous_tokens is None:
            prefix = torch.full(
                (batch, 4), self.vocab_size,
                dtype=torch.long, device=input_ids.device,
            )
        else:
            if (
                not isinstance(previous_tokens, Tensor)
                or tuple(previous_tokens.shape) != (batch, 4)
                or previous_tokens.dtype != torch.long
                or previous_tokens.device != input_ids.device
            ):
                raise ValueError("previous_tokens must be int64 [batch,4] on the input device")
            if bool(((previous_tokens < 0) | (previous_tokens > self.vocab_size)).any()):
                raise ValueError("previous_tokens contain an invalid token ID")
            prefix = previous_tokens
        joined = torch.cat((prefix, input_ids.to(torch.long)), dim=1)
        tail_positions = lengths.unsqueeze(1) + torch.arange(
            4, dtype=torch.long, device=input_ids.device
        ).unsqueeze(0)
        next_tokens = joined.gather(1, tail_positions).contiguous()
        if time == 0:
            empty = self.projection.weight.new_empty((batch, 0, self.model_dim))
            return (empty, next_tokens) if return_state else empty
        windows = joined.unfold(1, 4, 1)[:, :time, :]
        valid = windows.lt(256).all(dim=-1) & mask
        safe_ids = windows.clamp(min=0, max=self.vocab_size)
        embedded = self.byte_embedding(safe_ids)
        features = self.norm(self.projection(embedded.reshape(batch, time, 4 * self.byte_dim)))
        features = features * valid.unsqueeze(-1).to(dtype=features.dtype)
        return (features, next_tokens) if return_state else features


class ImageSensorEncoder(nn.Module):
    """Small trainable RGB encoder; inputs are normalized [B,3,H,W] tensors."""

    def __init__(self, model_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, model_dim),
            nn.LayerNorm(model_dim),
        )

    def forward(self, images: Tensor) -> Tensor:
        if not isinstance(images, Tensor) or images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape [batch, 3, height, width]")
        if not torch.is_floating_point(images):
            raise TypeError("images must be floating-point RGB tensors")
        if not bool(torch.isfinite(images).all()):
            raise ValueError("images contain NaN or Inf")
        return self.encoder(images)


class AudioSensorEncoder(nn.Module):
    """Small trainable mono-waveform encoder; caller normalizes sample rate/amplitude."""

    def __init__(self, model_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, model_dim),
            nn.LayerNorm(model_dim),
        )

    def forward(self, waveform: Tensor) -> Tensor:
        if not isinstance(waveform, Tensor):
            raise TypeError("audio_waveform must be a tensor")
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.ndim != 3 or waveform.shape[1] != 1 or waveform.shape[2] < 16:
            raise ValueError("audio_waveform must have shape [batch, samples] or [batch, 1, samples>=16]")
        if not torch.is_floating_point(waveform):
            raise TypeError("audio_waveform must be floating point")
        if not bool(torch.isfinite(waveform).all()):
            raise ValueError("audio_waveform contains NaN or Inf")
        return self.encoder(waveform)


@dataclass(frozen=True)
class QZ1AdvancedMemoryState:
    """Explicit per-conversation state for every advanced memory component."""

    base_state: QZ1BrainMemoryState
    sparse_state: Optional[Tensor]
    powerlaw_state: Optional[Tensor]
    hopfield_state: HopfieldCacheState
    step: int = 0
    byte_tail: Optional[Tensor] = None

    def detach(self) -> "QZ1AdvancedMemoryState":
        return QZ1AdvancedMemoryState(
            base_state=self.base_state.detach(),
            sparse_state=self.sparse_state.detach() if self.sparse_state is not None else None,
            powerlaw_state=self.powerlaw_state.detach() if self.powerlaw_state is not None else None,
            hopfield_state=self.hopfield_state.detach(),
            step=self.step,
            byte_tail=self.byte_tail.detach() if self.byte_tail is not None else None,
        )

    def to(self, device: torch.device | str) -> "QZ1AdvancedMemoryState":
        return QZ1AdvancedMemoryState(
            base_state=self.base_state.to(device),
            sparse_state=self.sparse_state.to(device) if self.sparse_state is not None else None,
            powerlaw_state=self.powerlaw_state.to(device) if self.powerlaw_state is not None else None,
            hopfield_state=self.hopfield_state.to(device),
            step=self.step,
            byte_tail=self.byte_tail.to(device) if self.byte_tail is not None else None,
        )


    def state_dict(self) -> dict[str, object]:
        """Return a detached CPU snapshot of recurrent, episodic and byte-tail state."""
        return {
            "format": "qz1-advanced-memory-state-v2",
            "base_state": self.base_state.state_dict(),
            "sparse_state": self.sparse_state.detach().cpu().clone() if self.sparse_state is not None else None,
            "powerlaw_state": self.powerlaw_state.detach().cpu().clone() if self.powerlaw_state is not None else None,
            "hopfield_state": {
                "keys": self.hopfield_state.keys.detach().cpu().clone(),
                "values": self.hopfield_state.values.detach().cpu().clone(),
                "valid": self.hopfield_state.valid.detach().cpu().clone(),
                "last_access_step": self.hopfield_state.last_access_step.detach().cpu().clone(),
            },
            "step": self.step,
            "byte_tail": self.byte_tail.detach().cpu().clone() if self.byte_tail is not None else None,
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, object]) -> "QZ1AdvancedMemoryState":
        """Restore a strict session snapshot; model-specific shapes are checked on forward."""
        required = {
            "format", "base_state", "sparse_state", "powerlaw_state",
            "hopfield_state", "step", "byte_tail",
        }
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("advanced memory snapshot has an invalid schema")
        if payload["format"] != "qz1-advanced-memory-state-v2":
            raise ValueError("unsupported advanced memory snapshot format")
        step = payload["step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("advanced memory snapshot step is invalid")
        sparse = payload["sparse_state"]
        powerlaw = payload["powerlaw_state"]
        byte_tail = payload["byte_tail"]
        for value, name in ((sparse, "sparse_state"), (powerlaw, "powerlaw_state")):
            if value is not None and (
                not isinstance(value, Tensor)
                or not torch.is_floating_point(value)
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError(f"advanced memory snapshot {name} is invalid")
        if byte_tail is not None and (
            not isinstance(byte_tail, Tensor)
            or byte_tail.ndim != 2
            or byte_tail.shape[1] != 4
            or byte_tail.dtype != torch.long
        ):
            raise ValueError("advanced memory snapshot byte_tail must be int64 [batch,4]")
        hopfield = payload["hopfield_state"]
        hopfield_keys = {"keys", "values", "valid", "last_access_step"}
        if not isinstance(hopfield, dict) or set(hopfield) != hopfield_keys:
            raise ValueError("advanced memory snapshot Hopfield state is invalid")
        keys, values = hopfield["keys"], hopfield["values"]
        valid, access = hopfield["valid"], hopfield["last_access_step"]
        if (
            not isinstance(keys, Tensor) or keys.ndim != 3
            or not isinstance(values, Tensor) or values.ndim != 3
            or keys.shape[:2] != values.shape[:2]
            or not torch.is_floating_point(keys) or not torch.is_floating_point(values)
            or keys.device != values.device or keys.dtype != values.dtype
            or not bool(torch.isfinite(keys).all()) or not bool(torch.isfinite(values).all())
        ):
            raise ValueError("advanced memory snapshot Hopfield keys/values are invalid")
        if (
            not isinstance(valid, Tensor) or valid.dtype != torch.bool
            or tuple(valid.shape) != tuple(keys.shape[:2]) or valid.device != keys.device
        ):
            raise ValueError("advanced memory snapshot Hopfield valid mask is invalid")
        if (
            not isinstance(access, Tensor) or access.dtype != torch.long
            or tuple(access.shape) != tuple(keys.shape[:2]) or access.device != keys.device
        ):
            raise ValueError("advanced memory snapshot Hopfield access metadata is invalid")
        base_state = QZ1BrainMemoryState.from_state_dict(payload["base_state"])
        if base_state.batch_size not in (None, keys.shape[0]):
            raise ValueError("advanced memory snapshot base/Hopfield batch sizes differ")
        if byte_tail is not None and byte_tail.shape[0] != keys.shape[0]:
            raise ValueError("advanced memory snapshot byte-tail batch size differs")
        state = HopfieldCacheState(
            keys=keys,
            values=values,
            valid=valid,
            last_access_step=access,
        )
        return cls(
            base_state=base_state,
            sparse_state=sparse,
            powerlaw_state=powerlaw,
            hopfield_state=state,
            step=step,
            byte_tail=byte_tail,
        )


@dataclass(frozen=True)
class QZ1AdvancedOutput:
    logits: Tensor
    loss: Optional[Tensor]
    control: object
    conflict: ACCConflictOutput
    plan: BidirectionalPlanOutput
    hidden_states: Tensor
    cache_diagnostics: dict[str, Tensor]
    environment_action_logits: Tensor
    environment_value: Tensor
    thought_steps: Tensor
    modality_flags: Tensor


@dataclass(frozen=True)
class QZ1AdvancedRun:
    output: QZ1AdvancedOutput
    memory_state: QZ1AdvancedMemoryState


class QZ1AdvancedBrain40M(nn.Module):
    """One integrated model composed around the existing QZ1 40M Brain.

    Added trainable components: causal byte patches, sparse-bank delta memory,
    multi-pole memory, bounded means-ends planning and a cache read projection.
    Hopfield cache slots and replay transitions are runtime state, not weights.
    """

    ARCHITECTURE = "QZ1-Brain-Memory-40M-Advanced-v2"
    MEMORY_FORMAT = "qz1-advanced-memory-state-v2"

    def __init__(
        self,
        base_brain: QZ1BrainMemory40M,
        *,
        sparse_banks: int = 8,
        active_banks: int = 2,
        powerlaw_poles: int = 3,
        hopfield_capacity: int = 64,
        latent_steps: int = 4,
        min_thought_steps: int = 3,
        max_thought_steps: int = 8,
    ) -> None:
        super().__init__()
        if not isinstance(base_brain, QZ1BrainMemory40M):
            raise TypeError("base_brain must be the existing QZ1BrainMemory40M")
        if min(sparse_banks, active_banks, powerlaw_poles, hopfield_capacity, latent_steps) <= 0:
            raise ValueError("all advanced component sizes must be positive")
        if not 1 <= min_thought_steps <= max_thought_steps <= 8:
            raise ValueError("thought loop must satisfy 1 <= min <= max <= 8")
        if active_banks > sparse_banks:
            raise ValueError("active_banks cannot exceed sparse_banks")
        self.base = base_brain
        cfg = base_brain.config
        width = cfg.model_dim
        self.byte_patch = CausalBytePatchEncoder(width, vocab_size=cfg.vocab_size)
        self.sparse_memory = SparseBankDeltaMemory(
            width,
            num_banks=sparse_banks,
            active_banks=active_banks,
            num_heads=cfg.num_heads,
            key_dim=cfg.key_dim,
            value_dim=cfg.value_dim,
            debug_checks=False,
        )
        self.powerlaw_memory = PowerLawMultiPoleMemory(
            model_dim=width,
            num_heads=cfg.num_heads,
            key_dim=cfg.key_dim,
            value_dim=cfg.value_dim,
            num_poles=powerlaw_poles,
            debug_checks=False,
        )
        self.planner = BidirectionalMeansEndsPlanner(width, latent_steps=latent_steps)
        self.conflict_monitor = ACCConflictMonitor()
        self.hopfield = HopfieldCache(
            capacity=hopfield_capacity, key_dim=width, value_dim=width
        )
        self.hopfield_projection = nn.Linear(width, width, bias=False)
        self.output_norm = nn.LayerNorm(width)
        self.environment_action_head = nn.Linear(width, 5)
        self.environment_value_head = nn.Linear(width, 1)
        self.image_sensor = ImageSensorEncoder(width)
        self.audio_sensor = AudioSensorEncoder(width)
        self.image_sensor_gate = nn.Parameter(torch.tensor(-2.0))
        self.audio_sensor_gate = nn.Parameter(torch.tensor(-2.0))
        # Small initial residual gates protect the pretrained/base path.
        self.byte_patch_gate = nn.Parameter(torch.tensor(-2.0))
        self.sparse_gate = nn.Parameter(torch.tensor(-2.0))
        self.powerlaw_gate = nn.Parameter(torch.tensor(-2.0))
        self.hopfield_gate = nn.Parameter(torch.tensor(-2.0))
        self.planner_gate = nn.Parameter(torch.tensor(-2.0))
        # Explicit offline replay buffer. It is intentionally not an autonomous
        # scheduler and never updates weights without a separately approved trainer.
        self.replay_buffer = HippocampalReverseSWRReplay(capacity=128)

        self.sparse_banks = sparse_banks
        self.active_banks = active_banks
        self.powerlaw_poles = powerlaw_poles
        self.hopfield_capacity = hopfield_capacity
        self.latent_steps = latent_steps
        self.min_thought_steps = min_thought_steps
        self.max_thought_steps = max_thought_steps

    def parameter_count(self, *, trainable_only: bool = True) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if (parameter.requires_grad or not trainable_only)
        )

    def initial_memory_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> QZ1AdvancedMemoryState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        target = torch.device(device)
        return QZ1AdvancedMemoryState(
            base_state=self.base.initial_memory_state(batch_size=batch_size),
            sparse_state=None,
            powerlaw_state=None,
            hopfield_state=self.hopfield.init_state(batch_size, target, dtype=dtype),
            step=0,
            byte_tail=torch.full(
                (batch_size, 4), self.base.config.vocab_size,
                dtype=torch.long, device=target,
            ),
        )

    def reset_memory_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> QZ1AdvancedMemoryState:
        return self.initial_memory_state(batch_size, device=device, dtype=dtype)

    def forward_with_memory_state(
        self,
        input_ids: Tensor,
        memory_state: Optional[QZ1AdvancedMemoryState] = None,
        *,
        labels: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        images: Optional[Tensor] = None,
        audio_waveform: Optional[Tensor] = None,
    ) -> QZ1AdvancedRun:
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[0] <= 0:
            raise ValueError("input_ids must have shape [batch, time] with a non-empty batch")
        batch, time = input_ids.shape
        if time <= 0:
            raise ValueError("input_ids time dimension must be non-empty")
        device = next(self.parameters()).device
        if attention_mask is None:
            mask = torch.ones((batch, time), dtype=torch.bool, device=device)
        else:
            mask = attention_mask
        state = memory_state or self.initial_memory_state(batch, device=device)
        if not isinstance(state, QZ1AdvancedMemoryState):
            raise TypeError("memory_state must be QZ1AdvancedMemoryState")
        if isinstance(state.step, bool) or not isinstance(state.step, int) or state.step < 0:
            raise ValueError("advanced memory step must be a non-negative integer")
        if state.hopfield_state.keys.shape[0] != batch:
            raise ValueError("advanced memory batch size mismatch")
        if state.hopfield_state.keys.device != device:
            raise ValueError("advanced memory state is on a different device")
        if state.byte_tail is not None and (
            tuple(state.byte_tail.shape) != (batch, 4)
            or state.byte_tail.dtype != torch.long
            or state.byte_tail.device != device
            or bool(((state.byte_tail < 0) | (state.byte_tail > self.base.config.vocab_size)).any())
        ):
            raise ValueError("advanced byte-tail state must be valid int64 [batch,4] on the model device")
        if mask.shape != (batch, time) or mask.dtype != torch.bool or mask.device != device:
            raise ValueError("attention_mask must be boolean [batch,time] on the model device")
        if not bool(mask.any(dim=1).all()):
            raise ValueError("every sequence must contain at least one valid token")
        lengths = mask.to(torch.long).sum(dim=1)
        expected_mask = (
            torch.arange(time, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        )
        if not torch.equal(mask, expected_mask):
            raise ValueError("attention_mask must describe contiguous right-padding only")
        if labels is not None and (
            not isinstance(labels, Tensor)
            or labels.shape != input_ids.shape
            or labels.device != device
            or labels.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("labels must be integer [batch,time] on the model device")

        base_state = state.base_state
        modality_flags = torch.zeros((batch, 2), dtype=torch.bool, device=device)
        if images is not None:
            if images.device != device or images.shape[0] != batch:
                raise ValueError("images must share the model device and batch size")
            image_feature = self.image_sensor(images)
            image_feature = torch.sigmoid(self.image_sensor_gate) * image_feature
            _, image_states = self.base.core.inject_exact_feature(
                image_feature, initial_states=base_state.layer_states
            )
            base_state = QZ1BrainMemoryState(
                format=base_state.format,
                batch_size=batch,
                layer_states=tuple(image_states),
                model_fingerprint=base_state.model_fingerprint,
            )
            modality_flags[:, 0] = True
        if audio_waveform is not None:
            if audio_waveform.device != device or audio_waveform.shape[0] != batch:
                raise ValueError("audio_waveform must share the model device and batch size")
            audio_feature = self.audio_sensor(audio_waveform)
            audio_feature = torch.sigmoid(self.audio_sensor_gate) * audio_feature
            _, audio_states = self.base.core.inject_exact_feature(
                audio_feature, initial_states=base_state.layer_states
            )
            base_state = QZ1BrainMemoryState(
                format=base_state.format,
                batch_size=batch,
                layer_states=tuple(audio_states),
                model_fingerprint=base_state.model_fingerprint,
            )
            modality_flags[:, 1] = True

        base_run = self.base.forward_with_memory_state(
            input_ids,
            base_state,
            attention_mask=mask,
        )
        hidden = base_run.output.hidden_states
        if hidden is None:
            raise RuntimeError("base Brain did not return hidden states")

        byte_features, next_byte_tail = self.byte_patch(
            input_ids, state.byte_tail, valid_mask=mask, return_state=True
        )
        sparse_output, sparse_state = self.sparse_memory(
            hidden,
            initial_state=state.sparse_state,
            return_state=True,
            valid_mask=mask,
        )
        power_output, power_state = self.powerlaw_memory(
            hidden,
            initial_state=state.powerlaw_state,
            return_state=True,
            valid_mask=mask,
        )

        row = torch.arange(batch, device=device)
        last_indices = mask.to(torch.long).sum(dim=1) - 1
        last_hidden = hidden[row, last_indices]
        first_hidden = hidden[:, 0]
        cached, _, read_state, cache_diagnostics = self.hopfield.read(
            last_hidden, state.hopfield_state, step=state.step
        )
        next_cache_state, write_diagnostics = self.hopfield.write(
            last_hidden, last_hidden, read_state, step=state.step
        )
        cache_diagnostics = {
            **cache_diagnostics,
            "write_surprise": write_diagnostics["surprise"],
            "cache_evicted": write_diagnostics["evicted"],
        }

        fused = (
            hidden
            + torch.sigmoid(self.byte_patch_gate) * byte_features
            + torch.sigmoid(self.sparse_gate) * sparse_output
            + torch.sigmoid(self.powerlaw_gate) * power_output
        )
        fused_last = fused[row, last_indices]
        current_thought = fused_last + torch.sigmoid(self.hopfield_gate) * self.hopfield_projection(cached)
        thought_steps = torch.zeros(batch, dtype=torch.float32, device=device)

        # Bounded latent THINK loop. At least min_thought_steps run; later
        # iterations freeze per-example once uncertainty, residual and ACC
        # conflict are all below their calibrated stop thresholds.
        for iteration in range(self.max_thought_steps):
            candidate_plan = self.planner(current_thought)
            candidate = current_thought + torch.sigmoid(self.planner_gate) * (
                candidate_plan.plan_state - current_thought
            )
            candidate_control = self.base.controller(candidate.unsqueeze(1))
            candidate_conflict = self.conflict_monitor(
                first_hidden,
                candidate,
                candidate_control.action_logits[:, 0, :],
            )
            uncertainty = candidate_control.uncertainty[:, 0]
            residual = candidate_control.residual[:, 0]
            should_continue = (
                (uncertainty > 0.35)
                | (residual > 0.50)
                | (candidate_conflict.energy > 0.80)
            )
            active = (
                torch.ones_like(should_continue)
                if iteration < self.min_thought_steps
                else should_continue
            )
            current_thought = torch.where(
                active.unsqueeze(-1), candidate, current_thought
            )
            thought_steps = thought_steps + active.to(dtype=torch.float32)

        plan = self.planner(current_thought)
        last_update = current_thought - fused_last
        last_mask = F.one_hot(last_indices, num_classes=time).to(dtype=hidden.dtype).unsqueeze(-1)
        fused = fused + last_mask * last_update.unsqueeze(1)

        logits = self.base.core.lm_head(self.output_norm(fused))
        control = self.base.controller(fused)
        last_fused = fused[row, last_indices]
        environment_action_logits = self.environment_action_head(last_fused)
        environment_value = self.environment_value_head(last_fused).squeeze(-1)
        conflict = self.conflict_monitor(
            first_hidden, last_fused,
            control.action_logits[row, last_indices],
        )

        loss = None
        if labels is not None:
            if time < 2:
                raise ValueError("at least two time steps are required for shifted loss")
            targets = labels[:, 1:].to(dtype=torch.long)
            valid = mask[:, :-1] & mask[:, 1:] & targets.ne(IGNORE_INDEX)
            targets = targets.masked_fill(~valid, IGNORE_INDEX)
            if bool(targets.ne(IGNORE_INDEX).any()):
                loss = F.cross_entropy(
                    logits[:, :-1, :].contiguous().view(-1, logits.shape[-1]),
                    targets.contiguous().view(-1),
                    ignore_index=IGNORE_INDEX,
                )
            else:
                loss = logits.sum() * 0.0

        next_state = QZ1AdvancedMemoryState(
            base_state=base_run.memory_state,
            sparse_state=sparse_state,
            powerlaw_state=power_state,
            hopfield_state=next_cache_state,
            step=state.step + 1,
            byte_tail=next_byte_tail,
        )
        return QZ1AdvancedRun(
            output=QZ1AdvancedOutput(
                logits=logits,
                loss=loss,
                control=control,
                conflict=conflict,
                plan=plan,
                hidden_states=fused,
                cache_diagnostics=cache_diagnostics,
                environment_action_logits=environment_action_logits,
                environment_value=environment_value,
                thought_steps=thought_steps,
                modality_flags=modality_flags,
            ),
            memory_state=next_state,
        )

    def record_experience(
        self,
        latent_state: Tensor,
        action: int,
        reward: float,
        value: float,
        next_value: float,
        *,
        terminal: bool = False,
    ) -> None:
        """Append one environment transition; terminal=True isolates episodes."""
        self.replay_buffer.append(
            latent_state, action, reward, value, next_value, terminal=terminal
        )

    def replay_targets(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return reverse lambda-returns, TD errors and priorities for offline review."""
        return self.replay_buffer.reverse_returns()

    def replay_state_dict(self) -> dict[str, object]:
        """Export replay records separately from learned model weights."""
        return self.replay_buffer.state_dict()

    def load_replay_state_dict(self, payload: dict[str, object]) -> None:
        """Restore replay records after validating their bounded state schema."""
        self.replay_buffer.load_state_dict(payload)

    def component_manifest(self) -> dict[str, object]:
        return {
            "architecture": self.ARCHITECTURE,
            "base_brain": self.base.component_manifest(),
            "base_parameter_count": self.base.parameter_count(trainable_only=False),
            "total_parameter_count": self.parameter_count(trainable_only=False),
            "integrated_components": {
                "causal_byte_patch_encoder": {
                    "enabled": True,
                    "preceding_bytes": 4,
                    "persistent_causal_tail": 4,
                    "lossless_tokenization": False,
                    "reduces_token_count": False,
                },
                "block_cayley_delta_memory": {"enabled": True, "layers": self.base.config.num_layers},
                "sparse_bank_delta_memory": {
                    "enabled": True, "banks": self.sparse_banks, "active_banks_per_token": self.active_banks,
                },
                "powerlaw_multipole_memory": {"enabled": True, "poles": self.powerlaw_poles},
                "hopfield_episodic_cache": {
                    "enabled": True, "capacity": self.hopfield_capacity,
                    "state_is_caller_owned": True,
                },
                "bidirectional_means_ends_planner": {
                    "enabled": True, "latent_steps": self.latent_steps,
                },
                "acc_conflict_monitor": {"enabled": True},
                "environment_action_head": {
                    "enabled": True, "actions": ["north", "east", "south", "west", "wait"]
                },
                "environment_value_head": {"enabled": True},
                "bounded_latent_thinking": {
                    "enabled": True,
                    "minimum_steps": self.min_thought_steps,
                    "maximum_steps": self.max_thought_steps,
                    "stop_signals": ["uncertainty", "residual", "ACC_conflict"],
                },
                "image_sensor_encoder": {"enabled": True, "input": "normalized RGB tensor"},
                "audio_sensor_encoder": {"enabled": True, "input": "normalized mono waveform"},
                "hippocampal_reverse_swr_replay": {
                    "enabled": True, "capacity": 128,
                    "automatic_weight_updates": False,
                },
            },
            "environment": {
                "included": False,
                "connection": "external Gymnasium-compatible adapter; no simulator embedded",
            },
        }



def load_qz1_advanced_package(
    package_dir: str,
    *,
    device: torch.device | str = "cpu",
) -> QZ1AdvancedBrain40M:
    """Load and verify the integrated advanced checkpoint from a Drive package."""
    import json
    from pathlib import Path

    from .conversation_tokenizer import ByteConversationTokenizer
    import hashlib
    from .package_integrity import sha256_file, verify_package_integrity
    from .v4 import QMiniLDLV4Config

    root = Path(package_dir).expanduser().resolve()
    integrity = verify_package_integrity(root)
    if integrity.get("status") != "verified":
        raise ValueError("advanced model package failed integrity verification")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    integration = manifest.get("advanced_integration")
    if not isinstance(integration, dict) or integration.get("architecture") != QZ1AdvancedBrain40M.ARCHITECTURE:
        raise ValueError("package does not declare the supported advanced QZ1 architecture")

    base_payload = torch.load(
        root / "initial_checkpoint.pt", map_location="cpu", weights_only=True
    )
    active_checkpoint = integration.get("active_checkpoint", "advanced_initial_checkpoint.pt")
    if active_checkpoint not in ("advanced_initial_checkpoint.pt", "advanced_best_checkpoint.pt"):
        raise ValueError("manifest active advanced checkpoint path is not allow-listed")
    advanced_path = root / active_checkpoint
    payload = torch.load(advanced_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(base_payload, dict)
        or base_payload.get("format") != "qz1-brain-memory-initial-weights-v1"
        or not isinstance(payload, dict)
        or payload.get("format") != "qz1-advanced-brain-initial-weights-v1"
        or payload.get("architecture") != QZ1AdvancedBrain40M.ARCHITECTURE
        or payload.get("base_architecture") != "QZ1-Brain-Memory-40M"
    ):
        raise ValueError("unsupported advanced or base checkpoint format")
    config_payload = base_payload.get("model_config")
    if not isinstance(config_payload, dict):
        raise ValueError("base model configuration is missing")
    tokenizer = ByteConversationTokenizer.load(root / "tokenizer.json")
    if (
        tokenizer.fingerprint != payload.get("tokenizer_fingerprint")
        or tokenizer.fingerprint != base_payload.get("tokenizer_fingerprint")
    ):
        raise ValueError("advanced checkpoint tokenizer fingerprint mismatch")
    if payload.get("original_initial_checkpoint_sha256") != sha256_file(root / "initial_checkpoint.pt"):
        raise ValueError("original base checkpoint no longer matches the advanced migration record")
    options = payload.get("advanced_config")
    if not isinstance(options, dict) or set(options) != {
        "sparse_banks", "active_banks", "powerlaw_poles", "hopfield_capacity",
        "latent_steps", "min_thought_steps", "max_thought_steps"
    }:
        raise ValueError("advanced component configuration is malformed")

    with torch.device("cpu"):
        base = QZ1BrainMemory40M(
            QMiniLDLV4Config(**config_payload), enforce_40m_budget=False
        )
    if base_payload.get("parameter_count") != base.parameter_count(trainable_only=False):
        raise ValueError("base checkpoint parameter count mismatch")
    model = QZ1AdvancedBrain40M(base, **options)
    if payload.get("base_parameter_count") != base.parameter_count(trainable_only=False):
        raise ValueError("advanced checkpoint base parameter count mismatch")
    if payload.get("advanced_parameter_count") != model.parameter_count(trainable_only=False):
        raise ValueError("advanced checkpoint total parameter count mismatch")
    model.load_state_dict(payload["model_state"], strict=True)
    if any(not bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
        raise FloatingPointError("advanced checkpoint contains NaN or Inf parameters")
    checkpoint_digest = sha256_file(advanced_path)
    session_fingerprint = hashlib.sha256(
        (checkpoint_digest + ":" + tokenizer.fingerprint).encode("ascii")
    ).hexdigest()
    model.base.session_fingerprint = session_fingerprint
    model.session_fingerprint = session_fingerprint
    model = model.to(device)
    model.eval()
    return model


__all__ = [
    "AudioSensorEncoder",
    "CausalBytePatchEncoder",
    "ImageSensorEncoder",
    "QZ1AdvancedBrain40M",
    "QZ1AdvancedMemoryState",
    "QZ1AdvancedOutput",
    "QZ1AdvancedRun",
    "load_qz1_advanced_package",
]
