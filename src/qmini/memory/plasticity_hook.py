# SPDX-License-Identifier: Apache-2.0
"""Two-speed plasticity adapter over the existing QZ1 memory and SWR/Fisher code."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor

from qz1.swr_replay import (
    FisherCommitResult,
    FisherSleepConsolidator,
    HippocampalReverseSWRReplay,
    ReverseReplayBatch,
)

from qmini.core.interface import SensoryPacket
from qmini.core.qz1_brain import QZ1CognitiveBrain


@dataclass(frozen=True)
class PlasticitySleepReport:
    accepted: bool
    attempts: int
    anchor_loss_before: float
    anchor_loss_after: float
    result: Optional[FisherCommitResult]
    replay_batch: Optional[ReverseReplayBatch] = None


class PlasticityHook:
    """Expose caller-carried fast state and explicit slow Fisher consolidation.

    Fast plasticity is the brain's Block-Cayley recurrent memory_state returned
    after each call. Slow consolidation runs only when the caller explicitly
    invokes consolidate_sleep; this class schedules no episodes or sleep.
    """

    def __init__(
        self,
        brain: QZ1CognitiveBrain,
        *,
        replay_capacity: int = 128,
        learning_rate: float = 1.0e-2,
        fisher_decay: float = 0.95,
        fisher_damping: float = 1.0e-3,
        commit_fraction: float = 0.25,
    ) -> None:
        if not isinstance(brain, QZ1CognitiveBrain):
            raise TypeError("brain must be a QZ1CognitiveBrain")
        self.brain = brain
        self.replay = HippocampalReverseSWRReplay(capacity=replay_capacity)
        self.learning_rate = float(learning_rate)
        self.fisher_decay = float(fisher_decay)
        self.fisher_damping = float(fisher_damping)
        self.commit_fraction = float(commit_fraction)
        self._consolidator: Optional[FisherSleepConsolidator] = None

    def initial_fast_state(self, batch_size: int, **kwargs) -> dict[str, object]:
        """Create the explicit recurrent state used for step-by-step inference."""
        return self.brain.initial_memory_state(batch_size, **kwargs)

    def record_transition(
        self,
        state: Tensor,
        action: int,
        reward: float,
        value: float,
        next_value: float,
    ) -> None:
        """Store one detached transition for later caller-controlled replay."""
        self.replay.append(state, action, reward, value, next_value)

    def sample_replay(
        self,
        batch_size: int,
        *,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device | str] = None,
    ):
        target_device = (
            next(self.brain.parameters()).device
            if device is None else device
        )
        return self.replay.sample(
            batch_size, generator=generator, device=target_device
        )

    def _get_consolidator(self) -> FisherSleepConsolidator:
        if self._consolidator is None:
            parameters = tuple(
                parameter
                for parameter in self.brain.parameters()
                if parameter.requires_grad
            )
            self._consolidator = FisherSleepConsolidator(
                parameters,
                fisher_decay=self.fisher_decay,
                fisher_damping=self.fisher_damping,
                learning_rate=self.learning_rate,
                commit_fraction=self.commit_fraction,
            )
        return self._consolidator

    def _anchor_callable(self, anchor_batch) -> Callable[[], Tensor]:
        if callable(anchor_batch):
            return anchor_batch
        if not isinstance(anchor_batch, dict):
            raise TypeError(
                "anchor_batch must be callable or a mapping containing "
                "packet, next_obs and next_vitals"
            )
        supplied = anchor_batch.get("loss_fn")
        if supplied is not None:
            if not callable(supplied):
                raise TypeError("anchor_batch['loss_fn'] must be callable")
            return supplied

        packet = anchor_batch.get("packet")
        next_obs = anchor_batch.get("next_obs")
        next_vitals = anchor_batch.get("next_vitals")
        memory_state = anchor_batch.get("memory_state")
        if not isinstance(packet, SensoryPacket):
            raise TypeError("anchor_batch['packet'] must be a SensoryPacket")
        if not isinstance(next_obs, Tensor) or not isinstance(next_vitals, Tensor):
            raise TypeError("anchor next_obs and next_vitals must be tensors")

        def evaluate() -> Tensor:
            previous_mode = self.brain.training
            self.brain.eval()
            try:
                with torch.no_grad():
                    output = self.brain(
                        packet, memory_state=memory_state
                    )
                    return self.brain.compute_self_supervised_loss(
                        output, next_obs, next_vitals
                    )
            finally:
                self.brain.train(previous_mode)

        return evaluate

    def consolidate_sleep(
        self,
        experience_batch: dict[str, object],
        anchor_batch,
        *,
        maximum_anchor_increase: float = 0.0,
        rollback_attempts: int = 3,
        learning_rate: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> PlasticitySleepReport:
        """Apply PR #10 Fisher/Q5 consolidation under an anchor rollback gate.

        experience_batch supplies log-probability gradients and quantization
        scales from an external trainer. It may also supply a ReverseReplayBatch
        returned by sample_replay(); in that case reverse lambda returns provide
        advantages and prioritized-sampling weights provide importance weights.
        Alternatively, callers may supply advantages and importance_weights
        directly. This method invents no rewards or training trajectories.
        """
        if not isinstance(experience_batch, dict):
            raise TypeError("experience_batch must be a mapping")
        base_required = {"log_probability_gradients", "scales"}
        allowed = base_required | {
            "advantages", "importance_weights", "replay_batch"
        }
        keys = set(experience_batch)
        has_direct_targets = {
            "advantages", "importance_weights"
        }.issubset(keys)
        has_replay_batch = "replay_batch" in keys
        if (
            not base_required.issubset(keys)
            or not keys.issubset(allowed)
            or has_direct_targets == has_replay_batch
            or (("advantages" in keys) != ("importance_weights" in keys))
        ):
            raise ValueError(
                "experience_batch must contain log_probability_gradients and scales, "
                "plus either (advantages and importance_weights) or replay_batch"
            )
        replay_batch = experience_batch.get("replay_batch")
        if has_replay_batch:
            if not isinstance(replay_batch, ReverseReplayBatch):
                raise TypeError("replay_batch must be a ReverseReplayBatch")
            advantages = replay_batch.returns - replay_batch.values
            importance_weights = replay_batch.importance_weights
        else:
            advantages = experience_batch["advantages"]
            importance_weights = experience_batch["importance_weights"]
        if (
            isinstance(rollback_attempts, bool)
            or not isinstance(rollback_attempts, int)
            or rollback_attempts < 1
        ):
            raise ValueError("rollback_attempts must be a positive integer")
        if (
            isinstance(maximum_anchor_increase, bool)
            or not isinstance(maximum_anchor_increase, (int, float))
            or not torch.isfinite(torch.tensor(float(maximum_anchor_increase)))
            or maximum_anchor_increase < 0.0
        ):
            raise ValueError("maximum_anchor_increase must be finite and non-negative")

        anchor_loss_fn = self._anchor_callable(anchor_batch)
        consolidator = self._get_consolidator()
        parameters = tuple(
            parameter
            for parameter in self.brain.parameters()
            if parameter.requires_grad
        )
        parameter_snapshot = [
            parameter.detach().clone() for parameter in parameters
        ]
        fisher_snapshot = consolidator.state_dict()

        def restore() -> None:
            with torch.no_grad():
                for parameter, saved in zip(parameters, parameter_snapshot):
                    parameter.copy_(saved)
            consolidator.load_state_dict(fisher_snapshot)

        def anchor_value() -> float:
            with torch.no_grad():
                value = anchor_loss_fn()
            if not isinstance(value, Tensor) or value.numel() != 1:
                raise ValueError("anchor loss function must return one scalar tensor")
            if not bool(torch.isfinite(value).all()):
                raise ValueError("anchor loss must be finite")
            return float(value.detach().cpu().item())

        before = anchor_value()
        after = before
        base_lr = self.learning_rate if learning_rate is None else learning_rate
        if (
            isinstance(base_lr, bool)
            or not isinstance(base_lr, (int, float))
            or not torch.isfinite(torch.tensor(float(base_lr)))
            or base_lr <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")

        result: Optional[FisherCommitResult] = None
        try:
            for attempt in range(1, rollback_attempts + 1):
                if attempt > 1:
                    restore()
                result = consolidator.consolidate(
                    experience_batch["log_probability_gradients"],
                    advantages,
                    importance_weights,
                    experience_batch["scales"],
                    learning_rate=float(base_lr) / (2 ** (attempt - 1)),
                    generator=generator,
                )
                after = anchor_value()
                if after <= before + float(maximum_anchor_increase):
                    return PlasticitySleepReport(
                        True, attempt, before, after, result, replay_batch
                    )
            restore()
            return PlasticitySleepReport(
                False, rollback_attempts, before, after, result, replay_batch
            )
        except Exception:
            restore()
            raise
