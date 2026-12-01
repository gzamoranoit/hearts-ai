"""Base interface shared by every Hearts agent (search, heuristic, or neural)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

from hearts_ai.engine import Observation


class Agent(ABC):
    """All bots implement this single method so they are 100% swappable."""

    name: str = "Agent"

    @abstractmethod
    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        """Choose a legal card ID (0..51) given only the player's Observation."""
