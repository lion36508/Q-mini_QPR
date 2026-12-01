# SPDX-License-Identifier: Apache-2.0
"""Fixed-capacity reverse SWR replay and Fisher-weighted 5-Symbol sleep commit.

Replay targets are computed from the terminal end toward the beginning. The
Fisher consolidator applies a reward-weighted policy-gradient *ascent* update;
the positive sign is intentional. A negative sign would move against the
advantage-weighted log-policy gradient.

This file is a standalone reference component. It does not schedule real sleep,
infer rewards, or automatically modify a model's optimizer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class ReplayTransition:
    state: Tensor
    action: int
    reward: float
    value: float
    next_value: float
    terminal: bool = False


@dataclass(frozen=True, slots=True)
class ReverseReplayBatch:
    indices: Tensor
    states: Tensor
    actions: Tensor
    rewards: Tensor
    values: Tensor
    next_values: Tensor
    returns: Tensor
    td_errors: Tensor
    probabilities: Tensor
    importance_weights: Tensor


@dataclass(frozen=True, slots=True)
class FisherCommitResult:
    fisher_diagonal: tuple[Tensor, ...]
    shadow_residuals: tuple[Tensor, ...]
    committed_elements: int
    updated_elements: int


class HippocampalReverseSWRReplay:
    """At-most-128-transition ring buffer with reverse lambda returns."""

    def __init__(
        self,
        *,
        capacity: int = 128,
        discount: float = 0.99,
        lambda_td: float = 0.9,
        priority_exponent: float = 0.6,
        importance_exponent: float = 0.4,
        eps: float = 1e-6,
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 128:
            raise ValueError("capacity must be in [1, 128]")
        for value, name in (
            (discount, "discount"), (lambda_td, "lambda_td"),
            (priority_exponent, "priority_exponent"),
            (importance_exponent, "importance_exponent"), (eps, "eps"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite and numeric")
        if not 0.0 <= discount <= 1.0:
            raise ValueError("discount must be in [0, 1]")
        if not 0.0 <= lambda_td <= 1.0:
            raise ValueError("lambda_td must be in [0, 1]")
        if priority_exponent < 0 or importance_exponent < 0 or eps <= 0:
            raise ValueError("priority exponents must be non-negative and eps positive")
        self.capacity = capacity
        self.discount = float(discount)
        self.lambda_td = float(lambda_td)
        self.priority_exponent = float(priority_exponent)
        self.importance_exponent = float(importance_exponent)
        self.eps = float(eps)
        self._items: list[ReplayTransition] = []
        self._state_shape: tuple[int, ...] | None = None

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()
        self._state_shape = None

    def state_dict(self) -> dict[str, object]:
        """Return a detached replay snapshot preserving chronological order."""
        return {
            "format": "qz1-reverse-swr-v2",
            "capacity": self.capacity,
            "discount": self.discount,
            "lambda_td": self.lambda_td,
            "priority_exponent": self.priority_exponent,
            "importance_exponent": self.importance_exponent,
            "eps": self.eps,
            "items": [
                {
                    "state": item.state.detach().cpu().clone(),
                    "action": item.action,
                    "reward": item.reward,
                    "value": item.value,
                    "next_value": item.next_value,
                    "terminal": item.terminal,
                }
                for item in self._items
            ],
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Validate the complete replay before atomically replacing this buffer."""
        required = {
            "format", "capacity", "discount", "lambda_td",
            "priority_exponent", "importance_exponent", "eps", "items",
        }
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("replay state has an invalid schema")
        if state["format"] not in ("qz1-reverse-swr-v1", "qz1-reverse-swr-v2"):
            raise ValueError("unsupported replay state format")
        version_two = state["format"] == "qz1-reverse-swr-v2"
        for name, current in (
            ("capacity", self.capacity),
            ("discount", self.discount),
            ("lambda_td", self.lambda_td),
            ("priority_exponent", self.priority_exponent),
            ("importance_exponent", self.importance_exponent),
            ("eps", self.eps),
        ):
            value = state[name]
            if isinstance(current, int):
                valid = not isinstance(value, bool) and isinstance(value, int) and value == current
            else:
                valid = (
                    not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and math.isfinite(float(value))
                    and float(value) == current
                )
            if not valid:
                raise ValueError(f"replay {name} does not match this buffer")
        items = state["items"]
        if not isinstance(items, list) or len(items) > self.capacity:
            raise ValueError("replay items must be a list within capacity")

        staged = HippocampalReverseSWRReplay(
            capacity=self.capacity,
            discount=self.discount,
            lambda_td=self.lambda_td,
            priority_exponent=self.priority_exponent,
            importance_exponent=self.importance_exponent,
            eps=self.eps,
        )
        expected_item_keys = {"state", "action", "reward", "value", "next_value"}
        if version_two:
            expected_item_keys.add("terminal")
        for index, item in enumerate(items):
            if not isinstance(item, dict) or set(item) != expected_item_keys:
                raise ValueError(f"replay item {index} has an invalid schema")
            staged.append(
                item["state"],
                item["action"],
                item["reward"],
                item["value"],
                item["next_value"],
                terminal=item.get("terminal", False),
            )
        self._items = staged._items
        self._state_shape = staged._state_shape

    def append(
        self,
        state: Tensor,
        action: int,
        reward: float,
        value: float,
        next_value: float,
        *,
        terminal: bool = False,
    ) -> None:
        if not isinstance(state, Tensor) or state.ndim < 1 or not torch.is_floating_point(state):
            raise TypeError("state must be a floating-point tensor with at least one dimension")
        if not bool(torch.isfinite(state).all()):
            raise ValueError("state contains NaN or Inf")
        if isinstance(action, bool) or not isinstance(action, int):
            raise TypeError("action must be an integer")
        if not isinstance(terminal, bool):
            raise TypeError("terminal must be boolean")
        if action < 0:
            raise ValueError("action must be non-negative")
        scalars = (reward, value, next_value)
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in scalars):
            raise ValueError("reward, value and next_value must be finite real numbers")
        shape = tuple(state.shape)
        if self._state_shape is not None and shape != self._state_shape:
            raise ValueError("state shape cannot change while replay items are stored")
        if self._state_shape is None:
            self._state_shape = shape
        item = ReplayTransition(
            state=state.detach().to(device="cpu", dtype=torch.float32).contiguous().clone(),
            action=action,
            reward=float(reward),
            value=float(value),
            next_value=float(next_value),
            terminal=terminal,
        )
        if len(self._items) == self.capacity:
            self._items.pop(0)
        self._items.append(item)

    def reverse_returns(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return (lambda returns, TD errors, priorities) in chronological order."""
        if not self._items:
            raise RuntimeError("cannot replay an empty buffer")
        count = len(self._items)
        returns = torch.empty(count, dtype=torch.float64)
        errors = torch.empty(count, dtype=torch.float64)
        reverse_return = 0.0
        for index in range(count - 1, -1, -1):
            item = self._items[index]
            if item.terminal:
                continuation_value = 0.0
            else:
                continuation_value = (
                    (1.0 - self.lambda_td) * item.next_value
                    + self.lambda_td * reverse_return
                )
            target = item.reward + self.discount * continuation_value
            returns[index] = target
            errors[index] = target - item.value
            # The terminal transition's own reward still belongs to the
            # preceding transition in this episode. Its terminal flag only
            # cuts continuation while computing this transition's target.
            reverse_return = float(target)
        priorities = (errors.abs() + self.eps).pow(self.priority_exponent)
        return returns.float(), errors.float(), priorities.float()

    def sample(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> ReverseReplayBatch:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not self._items:
            raise RuntimeError("cannot sample an empty buffer")
        returns, errors, priorities = self.reverse_returns()
        probabilities = priorities / priorities.sum().clamp_min(self.eps)
        indices = torch.multinomial(
            probabilities, num_samples=batch_size, replacement=True, generator=generator
        )
        selected_probabilities = probabilities[indices]
        unnormalized = (len(self._items) * selected_probabilities).pow(
            -self.importance_exponent
        )
        importance = unnormalized / unnormalized.max().clamp_min(self.eps)
        states = torch.stack([self._items[int(i)].state for i in indices], dim=0)
        actions = torch.tensor([self._items[int(i)].action for i in indices], dtype=torch.long)
        rewards = torch.tensor([self._items[int(i)].reward for i in indices], dtype=torch.float32)
        values = torch.tensor([self._items[int(i)].value for i in indices], dtype=torch.float32)
        next_values = torch.tensor([self._items[int(i)].next_value for i in indices], dtype=torch.float32)
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        return ReverseReplayBatch(
            indices=indices.to(target_device),
            states=states.to(target_device),
            actions=actions.to(target_device),
            rewards=rewards.to(target_device),
            values=values.to(target_device),
            next_values=next_values.to(target_device),
            returns=returns[indices].to(target_device),
            td_errors=errors[indices].to(target_device),
            probabilities=selected_probabilities.to(target_device),
            importance_weights=importance.to(target_device),
        )


def stochastic_quantize_five_symbol(
    values: Tensor,
    scale: Tensor | float,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Unbiased stochastic rounding to {-1.5,-0.5,0,0.5,1.5} * scale.

    The expectation is exactly the input for values inside the representable
    interval [-1.5*scale, 1.5*scale]. Inputs outside that interval are rejected
    rather than silently clipped, preserving the stochastic-rounding contract.
    """
    if not isinstance(values, Tensor) or not torch.is_floating_point(values):
        raise TypeError("values must be a floating-point tensor")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("values contain NaN or Inf")
    scale_tensor = torch.as_tensor(scale, device=values.device, dtype=values.dtype)
    if not bool(torch.isfinite(scale_tensor).all()) or not bool((scale_tensor > 0).all()):
        raise ValueError("scale must be finite and strictly positive")
    try:
        normalized = values / scale_tensor
    except RuntimeError as exc:
        raise ValueError("scale is not broadcastable to values") from exc
    if not bool((normalized.abs() <= 1.5 + 1e-7).all()):
        raise ValueError("value is outside the five-symbol representable interval")

    levels = values.new_tensor((-1.5, -0.5, 0.0, 0.5, 1.5))
    flat = normalized.reshape(-1).contiguous()
    upper_index = torch.searchsorted(levels, flat, right=False).clamp(1, 4)
    lower_index = upper_index - 1
    lower = levels[lower_index]
    upper = levels[upper_index]
    probability_upper = ((flat - lower) / (upper - lower)).clamp(0.0, 1.0)
    random_values = torch.rand(
        flat.shape, device=values.device, dtype=values.dtype, generator=generator
    )
    rounded = torch.where(random_values < probability_upper, upper, lower)
    return (rounded.reshape_as(values) * scale_tensor).to(dtype=values.dtype)


class FisherSleepConsolidator:
    """Diagonal-Fisher policy-gradient sleep update with shadow Q5 residuals.

    The update maximizes the advantage-weighted log policy:
        Delta W = +lr * E[w_IS * A * grad(log pi)] / (F + damping)
    A negative sign would be gradient descent on expected return and is not
    the policy-gradient ascent rule used here.
    """

    def __init__(
        self,
        parameters: Sequence[Tensor],
        *,
        fisher_decay: float = 0.95,
        fisher_damping: float = 1e-3,
        learning_rate: float = 1e-2,
        commit_fraction: float = 0.25,
    ) -> None:
        if not parameters:
            raise ValueError("parameters cannot be empty")
        if any(not isinstance(p, Tensor) or not torch.is_floating_point(p) for p in parameters):
            raise TypeError("all parameters must be floating-point tensors")
        devices = {p.device for p in parameters}
        if len(devices) != 1:
            raise ValueError("all tracked parameters must share one device")
        for value, name in (
            (fisher_decay, "fisher_decay"), (fisher_damping, "fisher_damping"),
            (learning_rate, "learning_rate"), (commit_fraction, "commit_fraction"),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite and numeric")
        if not 0.0 <= fisher_decay < 1.0 or fisher_damping <= 0 or learning_rate <= 0:
            raise ValueError("invalid Fisher decay, damping or learning rate")
        if not 0.0 < commit_fraction <= 1.0:
            raise ValueError("commit_fraction must be in (0, 1]")
        self.parameters = tuple(parameters)
        self.fisher_decay = float(fisher_decay)
        self.fisher_damping = float(fisher_damping)
        self.learning_rate = float(learning_rate)
        self.commit_fraction = float(commit_fraction)
        self.fisher = [torch.zeros_like(p, memory_format=torch.preserve_format) for p in self.parameters]
        self.shadow_residual = [torch.zeros_like(p, memory_format=torch.preserve_format) for p in self.parameters]

    def state_dict(self) -> dict[str, list[Tensor]]:
        return {
            "fisher": [x.detach().clone() for x in self.fisher],
            "shadow_residual": [x.detach().clone() for x in self.shadow_residual],
        }

    def load_state_dict(self, state: dict[str, list[Tensor]]) -> None:
        if not isinstance(state, dict) or set(state) != {"fisher", "shadow_residual"}:
            raise ValueError("state must contain fisher and shadow_residual lists")
        for name in ("fisher", "shadow_residual"):
            values = state[name]
            if not isinstance(values, list) or len(values) != len(self.parameters):
                raise ValueError(f"{name} must match the tracked parameter count")
            for current, value, parameter in zip(getattr(self, name), values, self.parameters):
                if (
                    not isinstance(value, Tensor)
                    or value.shape != parameter.shape
                    or not torch.is_floating_point(value)
                ):
                    raise ValueError(f"{name} tensor shape or dtype mismatch")
                if value.device != parameter.device or not torch.isfinite(value).all():
                    raise ValueError(f"{name} tensor device or value is invalid")
                if name == "fisher" and not bool((value >= 0).all()):
                    raise ValueError("Fisher diagonal must be non-negative")
                current.copy_(value.to(dtype=current.dtype))

    @torch.no_grad()
    def consolidate(
        self,
        log_probability_gradients: Sequence[Tensor],
        advantages: Tensor,
        importance_weights: Tensor,
        scales: Sequence[Tensor | float],
        *,
        learning_rate: float | None = None,
        generator: torch.Generator | None = None,
    ) -> FisherCommitResult:
        """Accumulate Fisher/shadow updates and commit eligible Q5 coordinates."""
        count = len(self.parameters)
        if len(log_probability_gradients) != count or len(scales) != count:
            raise ValueError("gradients and scales must match the tracked parameter count")
        if not isinstance(advantages, Tensor) or not isinstance(importance_weights, Tensor):
            raise TypeError("advantages and importance_weights must be tensors")
        if advantages.ndim != 1 or importance_weights.shape != advantages.shape:
            raise ValueError("advantages and importance_weights must share shape [batch]")
        if not torch.is_floating_point(advantages) or not torch.is_floating_point(importance_weights):
            raise TypeError("advantages and importance weights must be floating point")
        batch = advantages.shape[0]
        if batch <= 0:
            raise ValueError("batch cannot be empty")
        device = self.parameters[0].device
        if advantages.device != device or importance_weights.device != device:
            raise ValueError("batch weights and parameters must share a device")
        if not bool(torch.isfinite(advantages).all() and torch.isfinite(importance_weights).all()):
            raise ValueError("advantages or importance weights contain NaN or Inf")
        if not bool((importance_weights >= 0).all()):
            raise ValueError("importance weights must be non-negative")
        lr = self.learning_rate if learning_rate is None else learning_rate
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(float(lr)) or lr <= 0:
            raise ValueError("learning_rate must be finite and positive")

        staged_fisher: list[Tensor] = []
        staged_residual: list[Tensor] = []
        staged_parameters: list[Tensor] = []
        committed = 0
        updated = 0
        for index, (parameter, gradients, scale) in enumerate(
            zip(self.parameters, log_probability_gradients, scales)
        ):
            if not bool(torch.isfinite(parameter.detach()).all()):
                raise ValueError(f"parameter[{index}] contains NaN or Inf")
            if not bool(torch.isfinite(self.fisher[index]).all() and (self.fisher[index] >= 0).all()):
                raise ValueError(f"fisher[{index}] is invalid")
            if not bool(torch.isfinite(self.shadow_residual[index]).all()):
                raise ValueError(f"shadow_residual[{index}] contains NaN or Inf")
            if not isinstance(gradients, Tensor) or gradients.shape != (batch, *parameter.shape):
                raise ValueError(f"log_probability_gradients[{index}] has the wrong shape")
            if gradients.device != device or not torch.is_floating_point(gradients):
                raise ValueError(f"log_probability_gradients[{index}] has the wrong device or dtype")
            if not bool(torch.isfinite(gradients).all()):
                raise ValueError(f"log_probability_gradients[{index}] contains NaN or Inf")
            scale_tensor = torch.as_tensor(scale, device=device, dtype=parameter.dtype)
            try:
                scale_tensor = torch.broadcast_to(scale_tensor, parameter.shape)
            except RuntimeError as exc:
                raise ValueError(f"scales[{index}] is not broadcastable to parameter shape") from exc
            if not bool(torch.isfinite(scale_tensor).all()) or not bool((scale_tensor > 0).all()):
                raise ValueError(f"scales[{index}] must be finite and positive")

            shape = (batch,) + (1,) * parameter.ndim
            weighted_advantage = (
                importance_weights.to(dtype=parameter.dtype)
                * advantages.to(dtype=parameter.dtype)
            ).reshape(shape)
            policy_gradient = (weighted_advantage * gradients.to(dtype=parameter.dtype)).mean(dim=0)
            fisher_sample = gradients.to(dtype=parameter.dtype).square().mean(dim=0)
            fisher_new = (
                self.fisher[index] * self.fisher_decay
                + fisher_sample * (1.0 - self.fisher_decay)
            )
            residual_new = self.shadow_residual[index] + float(lr) * policy_gradient / (
                fisher_new + self.fisher_damping
            )
            threshold = self.commit_fraction * scale_tensor
            commit_mask = residual_new.abs() >= threshold
            candidate = parameter.detach() + residual_new
            values_to_quantize = torch.where(
                commit_mask, candidate, torch.zeros_like(candidate)
            )
            quantized = stochastic_quantize_five_symbol(
                values_to_quantize, scale_tensor, generator=generator
            )
            parameter_new = torch.where(commit_mask, quantized, parameter.detach())
            residual_final = torch.where(commit_mask, candidate - quantized, residual_new)

            staged_fisher.append(fisher_new)
            staged_residual.append(residual_final)
            staged_parameters.append(parameter_new)
            committed += int(commit_mask.sum().item())
            updated += int(parameter.numel())

        # Commit all tensors only after every parameter/scale has validated.
        for index, (parameter, fisher_new, residual_new, parameter_new) in enumerate(zip(
            self.parameters, staged_fisher, staged_residual, staged_parameters
        )):
            parameter.copy_(parameter_new)
            self.fisher[index].copy_(fisher_new)
            self.shadow_residual[index].copy_(residual_new)
        return FisherCommitResult(
            fisher_diagonal=tuple(x.detach().clone() for x in self.fisher),
            shadow_residuals=tuple(x.detach().clone() for x in self.shadow_residual),
            committed_elements=committed,
            updated_elements=updated,
        )
