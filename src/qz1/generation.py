# SPDX-License-Identifier: Apache-2.0
"""Autoregressive inference for Q-Mini-LDL v4 with optional exact ALU dispatch."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import Tensor

from .cognitive import CognitiveAction, CognitiveDecision, decode_control_decision
from .runtime import QMiniLDLV4Runtime
from .scratchpad import ALUError, ExecutionResult
from .v4 import QMiniLDLV4


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 64
    do_sample: bool = True
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None
    allowed_token_ids: Optional[tuple[int, ...]] = None
    min_action_confidence: float = 0.50
    min_instruction_confidence: float = 0.20

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer")
        if not isinstance(self.do_sample, bool):
            raise TypeError("do_sample must be boolean")
        for value, name in (
            (self.temperature, "temperature"),
            (self.top_p, "top_p"),
            (self.min_action_confidence, "min_action_confidence"),
            (self.min_instruction_confidence, "min_instruction_confidence"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be finite and numeric")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if not 0.0 <= self.min_action_confidence <= 1.0:
            raise ValueError("min_action_confidence must be in [0, 1]")
        if not 0.0 <= self.min_instruction_confidence <= 1.0:
            raise ValueError("min_instruction_confidence must be in [0, 1]")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        for value, name in (
            (self.eos_token_id, "eos_token_id"),
            (self.pad_token_id, "pad_token_id"),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if self.allowed_token_ids is not None:
            if (
                not isinstance(self.allowed_token_ids, tuple)
                or not self.allowed_token_ids
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    for value in self.allowed_token_ids
                )
                or len(set(self.allowed_token_ids)) != len(self.allowed_token_ids)
            ):
                raise ValueError(
                    "allowed_token_ids must be a non-empty tuple of unique non-negative integers"
                )


@dataclass(frozen=True)
class GenerationEvent:
    step: int
    decision: Optional[CognitiveDecision]
    alu_result: Optional[ExecutionResult]
    error: Optional[str]


@dataclass(frozen=True)
class GenerationResult:
    sequences: Tensor
    new_tokens: Tensor
    states: tuple[Tensor, ...]
    finished: Tensor
    events: tuple[GenerationEvent, ...]
    power_law_states: Optional[tuple[Tensor, ...]] = None


def _sample_next_token(logits: Tensor, config: GenerationConfig) -> Tensor:
    if logits.ndim != 2:
        raise ValueError("generation logits must have shape [batch, vocab]")
    scores = logits.float()
    if not bool(torch.isfinite(scores).all()):
        raise FloatingPointError("generation logits contain NaN or Inf")
    vocab_size = scores.shape[-1]
    if config.allowed_token_ids is not None:
        if max(config.allowed_token_ids) >= vocab_size:
            raise ValueError(
                f"allowed_token_ids must be smaller than vocab_size={vocab_size}"
            )
        allowed = torch.zeros(vocab_size, dtype=torch.bool, device=scores.device)
        allowed[list(config.allowed_token_ids)] = True
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    if not config.do_sample:
        return scores.argmax(dim=-1, keepdim=True)

    scores = scores / float(config.temperature)
    if config.top_k > 0 and config.top_k < vocab_size:
        # Stable ordering makes ties deterministic and enforces exactly k
        # retained token IDs rather than retaining every token at the kth score.
        sorted_indices = torch.argsort(scores, descending=True, dim=-1, stable=True)
        remove_sorted = torch.ones_like(scores, dtype=torch.bool)
        remove_sorted[:, :config.top_k] = False
        remove_original = torch.zeros_like(remove_sorted).scatter(
            dim=-1, index=sorted_indices, src=remove_sorted
        )
        scores = scores.masked_fill(remove_original, float("-inf"))

    if config.top_p < 1.0:
        sorted_indices = torch.argsort(scores, descending=True, dim=-1, stable=True)
        sorted_scores = scores.gather(dim=-1, index=sorted_indices)
        sorted_probabilities = torch.softmax(sorted_scores, dim=-1)
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        remove = cumulative > float(config.top_p)
        # Keep the first token that crosses the nucleus threshold.
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        remove_original = torch.zeros_like(remove).scatter(
            dim=-1, index=sorted_indices, src=remove
        )
        scores = scores.masked_fill(remove_original, float("-inf"))

    probabilities = torch.softmax(scores, dim=-1)
    if (
        not bool(torch.isfinite(probabilities).all())
        or bool((probabilities.sum(dim=-1) <= 0).any())
    ):
        raise FloatingPointError("sampling distribution is invalid")
    return torch.multinomial(probabilities, num_samples=1)


def _freeze_finished_states(
    previous: tuple[Tensor, ...],
    updated: tuple[Tensor, ...],
    already_finished: Tensor,
) -> tuple[Tensor, ...]:
    if len(previous) != len(updated):
        raise ValueError("recurrent state count changed during generation")
    mask_shape = (already_finished.shape[0],) + (1,) * (previous[0].ndim - 1)
    mask = already_finished.view(mask_shape)
    return tuple(
        torch.where(mask, old_state, new_state)
        for old_state, new_state in zip(previous, updated)
    )


class QMiniLDLV4Generator:
    """Runs cached recurrent inference; no transformer KV cache is used."""

    def __init__(
        self,
        model: QMiniLDLV4,
        *,
        runtime: Optional[QMiniLDLV4Runtime] = None,
    ) -> None:
        if not isinstance(model, QMiniLDLV4):
            raise TypeError("model must be a QMiniLDLV4 instance")
        if runtime is not None and not isinstance(runtime, QMiniLDLV4Runtime):
            raise TypeError("runtime must be a QMiniLDLV4Runtime or None")
        self.model = model
        self.runtime = runtime

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        config: GenerationConfig = GenerationConfig(),
        *,
        initial_states: Optional[Sequence[Optional[Tensor]]] = None,
        initial_power_law_states: Optional[Sequence[Optional[Tensor]]] = None,
        attention_mask: Optional[Tensor] = None,
    ) -> GenerationResult:
        if not isinstance(config, GenerationConfig):
            raise TypeError("config must be a GenerationConfig")
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        if input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
            raise ValueError("input_ids must have non-empty batch and prompt dimensions")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer dtype")
        if self.runtime is not None and input_ids.shape[0] != 1:
            raise ValueError("a single scratchpad runtime currently supports batch_size=1")

        vocab_size = self.model.config.vocab_size
        # Validate user-supplied prompt IDs once at the API boundary. The
        # recurrent one-token loop below uses model-produced IDs and therefore
        # must not synchronize back to the host for another min/max per token.
        prompt_ids_cpu = input_ids.detach().to(device="cpu")
        if prompt_ids_cpu.numel() and (
            int(prompt_ids_cpu.min()) < 0
            or int(prompt_ids_cpu.max()) >= vocab_size
        ):
            raise ValueError(f"input_ids must be in [0, {vocab_size - 1}]")

        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device=device, dtype=torch.long)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
        else:
            if not isinstance(attention_mask, Tensor) or tuple(attention_mask.shape) != tuple(input_ids.shape):
                raise ValueError("attention_mask must have the same [batch, time] shape as input_ids")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be boolean")
            attention_mask = attention_mask.to(device=device)
        lengths = attention_mask.sum(dim=1)
        if not bool((lengths > 0).all()):
            raise ValueError("every prompt must contain at least one valid token")
        expected_mask = (
            torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        if not torch.equal(attention_mask, expected_mask):
            raise ValueError("attention_mask must describe contiguous right-padding only")
        for token, name in (
            (config.eos_token_id, "eos_token_id"),
            (config.pad_token_id, "pad_token_id"),
        ):
            if token is not None and token >= vocab_size:
                raise ValueError(f"{name} must be smaller than vocab_size={vocab_size}")

        was_training = self.model.training
        self.model.eval()
        try:
            output = self.model(
                input_ids,
                initial_states=initial_states,
                initial_power_law_states=initial_power_law_states,
                return_states=True,
                attention_mask=attention_mask,
                validate_input_ids=False,
                validate_attention_mask=False,
            )
            if output.states is None:
                raise RuntimeError("model did not return recurrent states")
            states = output.states
            power_law_states = output.power_law_states
            finished = torch.zeros(input_ids.shape[0], device=device, dtype=torch.bool)
            generated: list[Tensor] = []
            events: list[GenerationEvent] = []

            for step in range(config.max_new_tokens):
                last_prompt_positions = lengths - 1 if step == 0 else None
                if last_prompt_positions is None:
                    step_logits = output.logits[:, -1, :]
                    control_time_index = -1
                else:
                    gather_index = last_prompt_positions.view(-1, 1, 1).expand(
                        -1, 1, output.logits.shape[-1]
                    )
                    step_logits = output.logits.gather(1, gather_index).squeeze(1)
                    control_time_index = int(last_prompt_positions[0].item())
                if self.runtime is not None:
                    decision: Optional[CognitiveDecision] = None
                    alu_result: Optional[ExecutionResult] = None
                    error_message: Optional[str] = None
                    try:
                        runtime_step = self.runtime.decode_and_dispatch(
                            output.control,
                            batch_index=0,
                            time_index=control_time_index,
                            min_action_confidence=config.min_action_confidence,
                            min_instruction_confidence=config.min_instruction_confidence,
                        )
                        decision = runtime_step.decision
                        alu_result = runtime_step.alu_result
                        if alu_result is not None:
                            injected = self.runtime.inject_alu_results(
                                self.model,
                                (alu_result,),
                                initial_states=states,
                                initial_power_law_states=power_law_states,
                            )
                            if self.model.config.power_law_poles > 0:
                                encoded_hidden, states, power_law_states = injected
                            else:
                                encoded_hidden, states = injected
                            step_logits = self.model.core.lm_head(encoded_hidden)
                    except (ALUError, TypeError, ValueError, IndexError) as exc:
                        error_message = f"{type(exc).__name__}: {exc}"
                    events.append(
                        GenerationEvent(step, decision, alu_result, error_message)
                    )

                previously_finished = finished.clone()
                next_token = _sample_next_token(step_logits, config)
                if bool(previously_finished.any()):
                    pad_value = (
                        config.pad_token_id
                        if config.pad_token_id is not None
                        else (config.eos_token_id if config.eos_token_id is not None else 0)
                    )
                    next_token = torch.where(
                        previously_finished.unsqueeze(-1),
                        torch.full_like(next_token, pad_value),
                        next_token,
                    )

                generated.append(next_token)
                if config.eos_token_id is not None:
                    finished = finished | next_token.squeeze(-1).eq(config.eos_token_id)

                # Process the sampled token so returned states can continue the session.
                next_output = self.model(
                    next_token,
                    initial_states=states,
                    initial_power_law_states=power_law_states,
                    return_states=True,
                    validate_input_ids=False,
                    validate_attention_mask=False,
                )
                if next_output.states is None:
                    raise RuntimeError("model did not return recurrent states")
                states = _freeze_finished_states(
                    states, next_output.states, previously_finished
                )
                if power_law_states is not None:
                    if next_output.power_law_states is None:
                        raise RuntimeError("model did not return power-law recurrent states")
                    power_law_states = _freeze_finished_states(
                        power_law_states,
                        next_output.power_law_states,
                        previously_finished,
                    )
                output = next_output

                if bool(finished.all()):
                    break

            new_tokens = torch.cat(generated, dim=1)
            sequences = torch.cat((input_ids, new_tokens), dim=1)
            return GenerationResult(
                sequences=sequences,
                new_tokens=new_tokens,
                states=states,
                finished=finished,
                events=tuple(events),
                power_law_states=power_law_states,
            )
        finally:
            self.model.train(was_training)
