# SPDX-License-Identifier: Apache-2.0
"""Bounded verifier-backed candidate rejection sampling (Stage 3)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Callable, Mapping, Optional


@dataclass(frozen=True)
class RejectionCandidate:
    answer: Any
    think_steps: int
    alu_calls: int
    payload: Mapping[str, Any]
    fingerprint: str


@dataclass(frozen=True)
class RejectionSamplingReport:
    accepted: tuple[RejectionCandidate, ...]
    rejected: int
    attempted: int
    selected: Optional[RejectionCandidate]
    max_think_steps: int
    max_alu_calls: int


def _canonical_fingerprint(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def bounded_verified_rejection_sample(
    prompt: Any,
    *,
    generate: Callable[[Any, int, int, int], Mapping[str, Any]],
    verify: Callable[[Any, Mapping[str, Any]], bool],
    max_candidates: int = 6,
    max_think_steps: int = 16,
    max_alu_calls: int = 8,
) -> RejectionSamplingReport:
    """Generate 4–8 bounded trajectories and keep only independent-verifier passes.

    generate(prompt, candidate_index, max_think_steps, max_alu_calls) must
    return answer/think_steps/alu_calls/payload. The verifier is a separately
    authored exact oracle; model confidence is never consulted. Among all
    verified candidates, selection minimizes declared compute cost
    (think_steps + 2*alu_calls), not self-reported confidence.
    """
    if not callable(generate) or not callable(verify):
        raise TypeError("generate and independent verify callbacks are required")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or not 4 <= max_candidates <= 8:
        raise ValueError("max_candidates must be an integer from 4 through 8")
    for value, name in (
        (max_think_steps, "max_think_steps"),
        (max_alu_calls, "max_alu_calls"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    accepted: list[RejectionCandidate] = []
    seen: set[str] = set()
    rejected = 0
    for index in range(max_candidates):
        try:
            raw = generate(prompt, index, max_think_steps, max_alu_calls)
            if not isinstance(raw, Mapping) or set(raw) != {
                "answer", "think_steps", "alu_calls", "payload"
            }:
                rejected += 1
                continue
            think_steps, alu_calls = raw["think_steps"], raw["alu_calls"]
            if (
                isinstance(think_steps, bool) or not isinstance(think_steps, int)
                or isinstance(alu_calls, bool) or not isinstance(alu_calls, int)
                or think_steps < 0 or think_steps > max_think_steps
                or alu_calls < 0 or alu_calls > max_alu_calls
                or not isinstance(raw["payload"], Mapping)
            ):
                rejected += 1
                continue
            canonical = {
                "answer": raw["answer"],
                "think_steps": think_steps,
                "alu_calls": alu_calls,
                "payload": dict(raw["payload"]),
            }
            fingerprint = _canonical_fingerprint(canonical)
            if fingerprint in seen:
                rejected += 1
                continue
            seen.add(fingerprint)
            verdict = verify(prompt, canonical)
            if not isinstance(verdict, bool) or not verdict:
                rejected += 1
                continue
            accepted.append(RejectionCandidate(
                answer=canonical["answer"],
                think_steps=think_steps,
                alu_calls=alu_calls,
                payload=canonical["payload"],
                fingerprint=fingerprint,
            ))
        except Exception:
            # Invalid trajectories and verifier failures are rejected closed.
            rejected += 1

    selected = None
    if accepted:
        selected = min(
            accepted,
            key=lambda item: (
                item.think_steps + 2 * item.alu_calls,
                item.fingerprint,
            ),
        )
    return RejectionSamplingReport(
        accepted=tuple(accepted),
        rejected=rejected,
        attempted=max_candidates,
        selected=selected,
        max_think_steps=max_think_steps,
        max_alu_calls=max_alu_calls,
    )


__all__ = [
    "RejectionCandidate",
    "RejectionSamplingReport",
    "bounded_verified_rejection_sample",
]
