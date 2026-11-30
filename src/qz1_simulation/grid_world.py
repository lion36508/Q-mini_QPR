# SPDX-License-Identifier: Apache-2.0
"""Small deterministic action/feedback environment for QZ1 experience experiments.

This simulator is intentionally outside the immutable Brain model package.
It provides explicit observations, actions, rewards, termination and reset.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Optional


@dataclass(frozen=True)
class GridWorldConfig:
    width: int = 5
    height: int = 5
    max_steps: int = 40

    def __post_init__(self) -> None:
        for value, name in (
            (self.width, "width"),
            (self.height, "height"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")


class QZ1GridWorld:
    """Navigate a bounded grid while avoiding fixed walls and reaching a goal.

    Actions: 0=north, 1=east, 2=south, 3=west, 4=wait.
    Reward: small per-step cost, larger collision penalty, positive goal reward.
    """

    ACTIONS = ("north", "east", "south", "west", "wait")
    DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0), (0, 0))

    def __init__(self, config: Optional[GridWorldConfig] = None) -> None:
        self.config = config or GridWorldConfig()
        self.walls = {
            (1, 1), (1, 2), (3, 2),
        }
        if any(x >= self.config.width or y >= self.config.height for x, y in self.walls):
            self.walls = set()
        self.rng = random.Random(0)
        self.position = (0, 0)
        self.goal = (self.config.width - 1, self.config.height - 1)
        self.steps = 0
        self.done = False
        self.last_action: Optional[int] = None
        self.reset(seed=0)

    def reset(self, *, seed: Optional[int] = None) -> tuple[str, dict[str, object]]:
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer")
            self.rng = random.Random(seed)
        free = [
            (x, y)
            for y in range(self.config.height)
            for x in range(self.config.width)
            if (x, y) not in self.walls
        ]
        if len(free) < 2:
            raise ValueError("grid must contain at least two traversable cells")
        self.position = self.rng.choice(free)
        choices = [point for point in free if point != self.position]
        self.goal = self.rng.choice(choices)
        self.steps = 0
        self.done = False
        self.last_action = None
        return self.observe(), {"position": self.position, "goal": self.goal}

    def observe(self) -> str:
        x, y = self.position
        gx, gy = self.goal
        blocked = []
        for action in range(4):
            dx, dy = self.DELTAS[action]
            candidate = (x + dx, y + dy)
            if (
                candidate[0] < 0
                or candidate[1] < 0
                or candidate[0] >= self.config.width
                or candidate[1] >= self.config.height
                or candidate in self.walls
            ):
                blocked.append(self.ACTIONS[action])
        blocked_text = ", ".join(blocked) if blocked else "none"
        return (
            f"You are at ({x},{y}) in a {self.config.width} by {self.config.height} grid. "
            f"The goal is at ({gx},{gy}). Manhattan distance is {abs(gx-x)+abs(gy-y)}. "
            f"Blocked directions: {blocked_text}. Choose north, east, south, west, or wait."
        )

    def step(self, action: int) -> tuple[str, float, bool, bool, dict[str, object]]:
        if self.done:
            raise RuntimeError("episode is finished; call reset() before another step")
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < len(self.ACTIONS):
            raise ValueError(f"action must be an integer in [0, {len(self.ACTIONS)-1}]")
        self.steps += 1
        self.last_action = action
        dx, dy = self.DELTAS[action]
        candidate = (self.position[0] + dx, self.position[1] + dy)
        reward = -0.01
        collision = False
        if action == 4:
            reward = -0.02
        elif (
            candidate[0] < 0
            or candidate[1] < 0
            or candidate[0] >= self.config.width
            or candidate[1] >= self.config.height
            or candidate in self.walls
        ):
            reward = -0.15
            collision = True
        else:
            self.position = candidate

        reached_goal = self.position == self.goal
        terminated = reached_goal
        truncated = self.steps >= self.config.max_steps and not terminated
        if reached_goal:
            reward = 1.0
        elif truncated:
            reward -= 0.25
        self.done = terminated or truncated
        info = {
            "position": self.position,
            "goal": self.goal,
            "action": self.ACTIONS[action],
            "collision": collision,
            "reached_goal": reached_goal,
            "step": self.steps,
        }
        return self.observe(), reward, terminated, truncated, info


__all__ = ["GridWorldConfig", "QZ1GridWorld"]
