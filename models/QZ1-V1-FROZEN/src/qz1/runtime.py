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

    def state_dict(self) -> dict[str, object]:
        """Capture the deterministic ALU, agenda and halting runtime state."""
        return {
            "format": "qz1-runtime-v1",
            "scratchpad": self.scratchpad.state_dict(),
            "agenda": self.agenda.state_dict(),
            "halting": self.halting.state_dict(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Validate runtime components in isolation, then replace them together."""
        required = {"format", "scratchpad", "agenda", "halting"}
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("runtime state has an invalid schema")
        if state["format"] != "qz1-runtime-v1":
            raise ValueError("unsupported runtime state format")

        scratchpad_state = state["scratchpad"]
        if not isinstance(scratchpad_state, dict):
            raise TypeError("runtime scratchpad state must be a dictionary")
        staged_scratchpad = ExactScratchpad(
            register_count=self.scratchpad.register_count,
            max_integer_bits=self.scratchpad.max_integer_bits,
            max_program_steps=scratchpad_state.get("max_program_steps"),
        )
        staged_scratchpad.load_state_dict(scratchpad_state)

        agenda_state = state["agenda"]
        if not isinstance(agenda_state, dict):
            raise TypeError("runtime agenda state must be a dictionary")
        agenda_weights = agenda_state.get("weights")
        if not isinstance(agenda_weights, (tuple, list)) or len(agenda_weights) != 3:
            raise ValueError("runtime agenda weights are invalid")
        staged_agenda = EpistemicAgenda(
            uncertainty_weight=agenda_weights[0],
            contradiction_weight=agenda_weights[1],
            information_gain_weight=agenda_weights[2],
        )
        staged_agenda.load_state_dict(agenda_state)

        halting_state = state["halting"]
        if not isinstance(halting_state, dict):
            raise TypeError("runtime halting state must be a dictionary")
        staged_halting = EpistemicHaltController(
            uncertainty_threshold=halting_state.get("uncertainty_threshold"),
            residual_threshold=halting_state.get("residual_threshold"),
            patience=halting_state.get("patience"),
            min_steps=halting_state.get("min_steps"),
            max_steps=halting_state.get("max_steps"),
        )
        staged_halting.load_state_dict(halting_state)

        self.scratchpad = staged_scratchpad
        self.agenda = staged_agenda
        self.halting = staged_halting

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


    def evaluate_arithmetic_prompt(self, prompt: str):
        """Evaluate the supported arithmetic grammar through an isolated exact ALU.

        This deterministic front-end is intentionally narrower than general
        language understanding. It never executes generated code and does not
        mutate the runtime's persistent controller scratchpad.
        """
        from .math_parser import execute_arithmetic_prompt

        return execute_arithmetic_prompt(
            prompt,
            register_count=self.scratchpad.register_count,
            max_integer_bits=self.scratchpad.max_integer_bits,
            max_program_steps=self.scratchpad.max_program_steps,
        )

    def observe_thinking_step(
        self, uncertainty: float, residual: float
    ) -> HaltingDecision:
        return self.halting.observe(uncertainty, residual)

    def reset_thinking(self) -> None:
        self.halting.reset()
