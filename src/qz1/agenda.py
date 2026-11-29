# SPDX-License-Identifier: Apache-2.0
"""Deterministic epistemic agenda for bounded internal task selection.

This is an auditable salience scheduler, not a claim to implement the full
variational Expected-Free-Energy objective from Active Inference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class AgendaItem:
    item_id: str
    prompt: str
    uncertainty: float
    contradiction: float = 0.0
    expected_information_gain: float = 0.0
    importance: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("item_id must be a non-empty string")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        for name in (
            "uncertainty",
            "contradiction",
            "expected_information_gain",
            "importance",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")


@dataclass(frozen=True)
class RankedAgendaItem:
    item: AgendaItem
    salience: float
    insertion_order: int


class EpistemicAgenda:
    """FIFO-stable priority queue for unresolved internal tasks.

    Salience is a bounded engineering heuristic. The coefficients sum to one,
    making the score lie in [0, 1]; ties are resolved by earlier insertion.
    """

    def __init__(
        self,
        *,
        uncertainty_weight: float = 0.45,
        contradiction_weight: float = 0.35,
        information_gain_weight: float = 0.20,
    ) -> None:
        weights = (
            uncertainty_weight,
            contradiction_weight,
            information_gain_weight,
        )
        if any(
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(float(weight))
            or weight < 0.0
            for weight in weights
        ):
            raise ValueError("agenda weights must be finite non-negative numbers")
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("agenda weights must sum to 1")
        self._weights = tuple(float(weight) for weight in weights)
        self._items: dict[str, RankedAgendaItem] = {}
        self._next_order = 0

    def __len__(self) -> int:
        return len(self._items)

    def add(self, item: AgendaItem) -> float:
        if not isinstance(item, AgendaItem):
            raise TypeError("item must be an AgendaItem")
        previous = self._items.get(item.item_id)
        order = previous.insertion_order if previous is not None else self._next_order
        if previous is None:
            self._next_order += 1
        wu, wc, wi = self._weights
        score = (
            wu * item.uncertainty
            + wc * item.contradiction
            + wi * item.expected_information_gain
        )
        self._items[item.item_id] = RankedAgendaItem(item, score, order)
        return score

    def remove(self, item_id: str) -> bool:
        return self._items.pop(item_id, None) is not None

    def peek(self) -> Optional[RankedAgendaItem]:
        if not self._items:
            return None
        return max(
            self._items.values(),
            key=lambda ranked: (ranked.salience, -ranked.insertion_order),
        )

    def pop(self) -> Optional[RankedAgendaItem]:
        ranked = self.peek()
        if ranked is not None:
            del self._items[ranked.item.item_id]
        return ranked

    def clear(self) -> None:
        self._items.clear()

    def state_dict(self) -> dict[str, object]:
        """Return a deterministic snapshot preserving tie-breaking order."""
        return {
            "format": "qz1-epistemic-agenda-v1",
            "weights": self._weights,
            "next_order": self._next_order,
            "items": [
                {
                    "item_id": ranked.item.item_id,
                    "prompt": ranked.item.prompt,
                    "uncertainty": ranked.item.uncertainty,
                    "contradiction": ranked.item.contradiction,
                    "expected_information_gain": ranked.item.expected_information_gain,
                    "importance": ranked.item.importance,
                    "insertion_order": ranked.insertion_order,
                }
                for ranked in sorted(
                    self._items.values(), key=lambda item: item.insertion_order
                )
            ],
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore the agenda atomically, preserving FIFO order for equal scores."""
        required = {"format", "weights", "next_order", "items"}
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError("agenda state has an invalid schema")
        if state["format"] != "qz1-epistemic-agenda-v1":
            raise ValueError("unsupported agenda state format")
        weights = state["weights"]
        if not isinstance(weights, (tuple, list)) or len(weights) != 3:
            raise ValueError("agenda weights must contain three values")
        staged = EpistemicAgenda(
            uncertainty_weight=weights[0],
            contradiction_weight=weights[1],
            information_gain_weight=weights[2],
        )
        if staged._weights != self._weights:
            raise ValueError("agenda weights do not match this scheduler")
        next_order = state["next_order"]
        items = state["items"]
        if isinstance(next_order, bool) or not isinstance(next_order, int) or next_order < 0:
            raise ValueError("agenda next_order must be a non-negative integer")
        if not isinstance(items, list):
            raise TypeError("agenda items must be a list")

        required_item = {
            "item_id", "prompt", "uncertainty", "contradiction",
            "expected_information_gain", "importance", "insertion_order",
        }
        seen_orders: set[int] = set()
        for index, data in enumerate(items):
            if not isinstance(data, dict) or set(data) != required_item:
                raise ValueError(f"agenda item {index} has an invalid schema")
            order = data["insertion_order"]
            if (
                isinstance(order, bool) or not isinstance(order, int)
                or order < 0 or order >= next_order or order in seen_orders
            ):
                raise ValueError(f"agenda item {index} has an invalid insertion_order")
            item = AgendaItem(
                item_id=data["item_id"],
                prompt=data["prompt"],
                uncertainty=data["uncertainty"],
                contradiction=data["contradiction"],
                expected_information_gain=data["expected_information_gain"],
                importance=data["importance"],
            )
            if item.item_id in staged._items:
                raise ValueError("agenda item identifiers must be unique")
            wu, wc, wi = staged._weights
            score = (
                wu * item.uncertainty
                + wc * item.contradiction
                + wi * item.expected_information_gain
            )
            staged._items[item.item_id] = RankedAgendaItem(item, score, order)
            seen_orders.add(order)
        staged._next_order = next_order
        self._items = staged._items
        self._next_order = staged._next_order
