# SPDX-License-Identifier: Apache-2.0
"""Non-differentiable, deterministic runtime boundary for Q-Mini-LDL v4."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .agenda import AgendaItem, EpistemicAgenda, RankedAgendaItem
from .cognitive import (
    CognitiveControlOutput,
    CognitiveDecision,
    EpistemicHaltController,
    HaltingDecision,
    decode_control_decision,
)
from .scratchpad import ExactScratchpad, ExecutionResult


@dataclass(frozen=True)
class RuntimeStep:
    decision: CognitiveDecision
    alu_result: Optional[ExecutionResult]


class QMiniLDLV4Runtime:
    """Owns exact scratchpad, epistemic agenda, and bounded halting policy.

    The runtime has no shell, filesystem, network, or arbitrary-code tool.
    Its only executable external operation is the closed deterministic ALU.
    """

    def __init__(
        self,
        *,
        register_count: int = 32,
        max_integer_bits: int = 4096,
        max_program_steps: int = 256,
        halting: Optional[EpistemicHaltController] = None,
        agenda: Optional[EpistemicAgenda] = None,
    ) -> None:
        self.scratchpad = ExactScratchpad(
            register_count=register_count,
            max_integer_bits=max_integer_bits,
            max_program_steps=max_program_steps,
        )
        self.halting = halting or EpistemicHaltController()
        self.agenda = agenda or EpistemicAgenda()

    def enqueue_internal_task(self, item: AgendaItem) -> float:
        """Add a caller-verified unresolved item to the internal agenda."""
        return self.agenda.add(item)

    def next_internal_task(self) -> Optional[RankedAgendaItem]:
        """Pop the most salient unresolved task; ties remain FIFO-stable."""
        return self.agenda.pop()

    def decode_and_dispatch(
        self,
        control: CognitiveControlOutput,
        *,
        batch_index: int = 0,
        time_index: int = -1,
        min_action_confidence: float = 0.50,
        min_instruction_confidence: float = 0.20,
    ) -> RuntimeStep:
        decision = decode_control_decision(
            control,
            batch_index=batch_index,
            time_index=time_index,
            min_action_confidence=min_action_confidence,
            min_instruction_confidence=min_instruction_confidence,
        )
        result = None
        if decision.instruction is not None:
            result = self.scratchpad.execute(decision.instruction)
        return RuntimeStep(decision, result)


    def inject_alu_results(
        self,
        model,
        results: tuple[ExecutionResult, ...] | list[ExecutionResult],
        *,
        initial_states=None,
        initial_power_law_states=None,
    ):
        """Feed exact ALU results into a compatible model's recurrent memories."""
        if not isinstance(results, (tuple, list)) or not results:
            raise ValueError("results must be a non-empty sequence of ExecutionResult")
        if any(not isinstance(result, ExecutionResult) for result in results):
            raise TypeError("every result must be an ExecutionResult")
        injector = getattr(model, "inject_exact_result", None)
        if not callable(injector):
            raise TypeError("model must expose inject_exact_result(values, initial_states=...)")
        return injector(
            tuple(result.value for result in results),
            initial_states=initial_states,
            initial_power_law_states=initial_power_law_states,
        )


    def observe_thinking_step(
        self, uncertainty: float, residual: float
    ) -> HaltingDecision:
        return self.halting.observe(uncertainty, residual)

    def reset_thinking(self) -> None:
        self.halting.reset()
