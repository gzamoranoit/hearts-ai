"""Level 2: Flat Monte Carlo (naive PIMC) — our first 100% game-agnostic AI.

Notice what this file does NOT import:
  No HEARTS, no QUEEN_OF_SPADES, no card_rank, no card_suit!
It knows ZERO Hearts strategy—only the generic engine interface:
  determinize() -> clone() -> step() -> final score.

Algorithm (for each decision):
1. Sample K plausible hidden worlds via ``determinize(obs, rng)``.
2. Using Common Random Numbers (same K worlds for every candidate move to cut
   variance), test each legal action `a`, play out the rest of the hand with a
   fast rollout policy, and record our final penalty score.
3. Pick the action `a` with the lowest average score across the K worlds.
"""

from __future__ import annotations

import random

from hearts_ai.agents.base import Agent
from hearts_ai.c_backend import c_flatmc_act, c_ismcts_pass_act
from hearts_ai.engine import GameState, HeartsEngine, Observation


class FlatMCAgent(Agent):
    """Depth-1 Monte Carlo rollout agent over determinized worlds."""

    def __init__(
        self,
        num_determinizations: int = 20,
        rollout_agent: Agent | None = None,
        name: str | None = None,
    ) -> None:
        self.num_determinizations = num_determinizations
        self.rollout_agent = rollout_agent
        if name is not None:
            self.name = name
        else:
            rollout_label = "Random" if rollout_agent is None else rollout_agent.name
            self.name = f"FlatMC(K={num_determinizations},{rollout_label})"

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        # Compiled C fast-path for pure random rollouts (~50-100x faster!)
        if self.rollout_agent is None:
            if obs.phase == "pass":
                # Scale pass search budget proportionally to K * len(legal)
                return c_ismcts_pass_act(
                    obs,
                    max(200, self.num_determinizations * len(legal)),
                    0.7,
                    rng.randrange(1 << 62),
                )
            return c_flatmc_act(obs, self.num_determinizations, rng.randrange(1 << 62))

        me = obs.player
        total_points = {action: 0.0 for action in legal}
        need_history = self.rollout_agent is not None
        worlds = HeartsEngine.determinize_batch(
            obs, rng, self.num_determinizations, keep_history=need_history
        )
        step = HeartsEngine.step

        # Paired sampling: evaluate every candidate move on the EXACT same K worlds
        for world in worlds:
            for action in legal:
                sim = world.clone(keep_history=need_history)
                step(sim, action, validate=False, record_history=need_history)
                self._playout(sim, rng)
                total_points[action] += sim.scores[me]

        # Hearts is a minimization game: pick the card with lowest expected penalty
        return min(legal, key=lambda a: total_points[a])

    def _playout(self, state: GameState, rng: random.Random) -> None:
        """Simulate from ``state`` until the hand finishes."""
        step = HeartsEngine.step
        legal_cards = HeartsEngine.legal_cards
        if self.rollout_agent is None:
            # Fast path: pure uniform random legal moves (zero domain knowledge)
            choice = rng.choice
            while not state.done:
                moves = legal_cards(state)
                action = moves[0] if len(moves) == 1 else choice(moves)
                step(state, action, validate=False, record_history=False)
        else:
            agent = self.rollout_agent
            while not state.done:
                obs = HeartsEngine.observe(state)
                mask = HeartsEngine.legal_actions(state)
                action = agent.act(obs, mask, rng)
                step(state, action, validate=False, record_history=True)
