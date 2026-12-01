"""Level 0: Uniformly random legal card baseline."""

from __future__ import annotations

import random

from hearts_ai.agents.base import Agent
from hearts_ai.engine import Observation


class RandomLegalAgent(Agent):
    """Picks uniformly at random among all legal actions."""

    def __init__(self, name: str = "Random") -> None:
        self.name = name

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [card for card, is_legal in enumerate(legal_mask) if is_legal]
        return rng.choice(legal)
