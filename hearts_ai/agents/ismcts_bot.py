"""Level 3: Single-Observer IS-MCTS (Information Set Monte Carlo Tree Search).

Still 100% game-agnostic (zero Hearts rules or strategy hardcoded!), but upgrades
FlatMC from depth-1 rollouts to a multi-trick search tree using UCB1 + availability.

The 4-step MCTS loop repeated ``num_iterations`` times per move:
1. Sample a fresh hidden world via ``HeartsEngine.determinize(obs, rng)``.
2. Selection: walk down the shared tree picking the highest UCB1 child among
   moves that are legal in THIS sampled world (using ``availability`` A_v).
3. Expansion: add one untried legal move as a new child node.
4. Rollout & Backpropagation: play out to hand end and update every visited node
   with the reward [0, 1] of the player who made the move leading into that node.
"""

from __future__ import annotations

import math
import random

from hearts_ai.agents.base import Agent
from hearts_ai.c_backend import (
    c_iimc_paired_act,
    c_ismcts_act,
    c_ismcts_mast_act,
    c_ismcts_pass_act,
    c_ismcts_pass_v2_act,
    c_ismcts_v2_act,
    c_pimc_maxn_act,
)
from hearts_ai.engine import MAX_HAND_POINTS, GameState, HeartsEngine, Observation


class _Node:
    """One node in the Information Set search tree."""

    __slots__ = (
        "move",
        "parent",
        "player_just_moved",
        "children",
        "visits",
        "total_reward",
        "availability",
    )

    def __init__(
        self,
        move: int | None = None,
        parent: _Node | None = None,
        player_just_moved: int | None = None,
    ) -> None:
        self.move = move
        self.parent = parent
        self.player_just_moved = player_just_moved
        self.children: dict[int, _Node] = {}
        self.visits: int = 0
        self.total_reward: float = 0.0
        # How many times this move was legal when its parent was visited
        self.availability: int = 0

    def ucb1(self, exploration: float) -> float:
        """Mean reward + curiosity bonus scaled by how often this card existed."""
        mean_reward = self.total_reward / self.visits
        bonus = exploration * math.sqrt(math.log(self.availability) / self.visits)
        return mean_reward + bonus


class ISMCTSAgent(Agent):
    """Single-Observer IS-MCTS agent (Cowling, Powley & Whitehouse, 2012).

    Supports modular general L3 search upgrades (all 100% game-agnostic in C):
    - ``use_match_utility``: optimize 100-pt match-win utility instead of single-hand points
    - ``use_graph``: Information-Set Transposition Table (DAG instead of tree)
    - ``nested_k`` / ``nested_plies``: Level-1 Recursive IIMC rollouts via fast FlatMC(k)
    - ``endgame_trick`` / ``endgame_worlds``: Exact PIMC-Max^n solver on Tricks >= endgame_trick
    """

    def __init__(
        self,
        num_iterations: int = 400,
        exploration: float = 0.7,
        rollout_agent: Agent | None = None,
        mast_tau: float = 0.0,
        mast_eps: float = 0.15,
        *,
        use_match_utility: bool = False,
        use_graph: bool = False,
        nested_k: int = 0,
        nested_plies: int = 0,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        pass_iterations: int | None = None,
        name: str | None = None,
    ) -> None:
        self.num_iterations = num_iterations
        self.exploration = exploration
        self.rollout_agent = rollout_agent
        self.mast_tau = mast_tau
        self.mast_eps = mast_eps
        self.use_match_utility = use_match_utility
        self.use_graph = use_graph
        self.nested_k = nested_k
        self.nested_plies = nested_plies
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self.pass_iterations = pass_iterations
        if name is not None:
            self.name = name
        else:
            if rollout_agent is not None:
                rollout_label = rollout_agent.name
            elif mast_tau > 0.0:
                rollout_label = f"MAST(t={mast_tau:g})"
            else:
                tags: list[str] = []
                if use_graph:
                    tags.append("Graph")
                if use_match_utility:
                    tags.append("MatchU")
                if nested_k > 0:
                    tags.append(f"IIMC(k={nested_k},p={nested_plies})")
                if endgame_trick < 13:
                    tags.append(f"Maxn@{endgame_trick}")
                rollout_label = "+".join(tags) if tags else "Random"
            self.name = f"ISMCTS(N={num_iterations},{rollout_label})"

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        # Compiled C fast-path when using built-in C rollouts (~50-100x faster!)
        if self.rollout_agent is None:
            use_v2 = (
                self.use_match_utility
                or self.use_graph
                or self.nested_k > 0
                or self.endgame_trick < 13
            )
            if obs.phase == "pass":
                p_iters = self.pass_iterations if self.pass_iterations is not None else self.num_iterations
                if use_v2:
                    return c_ismcts_pass_v2_act(
                        obs,
                        p_iters,
                        self.exploration,
                        use_match_utility=self.use_match_utility,
                        nested_k=self.nested_k,
                        nested_plies=self.nested_plies,
                        seed=rng.randrange(1 << 62),
                    )
                return c_ismcts_pass_act(
                    obs,
                    p_iters,
                    self.exploration,
                    rng.randrange(1 << 62),
                )
            if self.mast_tau > 0.0:
                return c_ismcts_mast_act(
                    obs,
                    self.num_iterations,
                    self.exploration,
                    self.mast_tau,
                    self.mast_eps,
                    rng.randrange(1 << 62),
                )
            if use_v2:
                return c_ismcts_v2_act(
                    obs,
                    self.num_iterations,
                    self.exploration,
                    use_match_utility=self.use_match_utility,
                    use_graph=self.use_graph,
                    nested_k=self.nested_k,
                    nested_plies=self.nested_plies,
                    endgame_trick=self.endgame_trick,
                    endgame_worlds=self.endgame_worlds,
                    seed=rng.randrange(1 << 62),
                )
            return c_ismcts_act(
                obs, self.num_iterations, self.exploration, rng.randrange(1 << 62)
            )

        root = _Node()
        need_history = self.rollout_agent is not None
        worlds = HeartsEngine.determinize_batch(
            obs, rng, self.num_iterations, keep_history=need_history
        )
        step = HeartsEngine.step
        legal_cards = HeartsEngine.legal_cards
        exp = self.exploration
        choice = rng.choice
        inv_max = 1.0 / MAX_HAND_POINTS

        for sim in worlds:
            node = root

            # 2. Selection: descend while all legal moves in `sim` are already expanded
            while not sim.done:
                moves = legal_cards(sim)
                children = node.children
                untried = [m for m in moves if m not in children]
                if untried:
                    break

                best_child: _Node | None = None
                best_score = -1.0
                for m in moves:
                    ch = children[m]
                    ch.availability += 1
                    score = ch.ucb1(exp)
                    if score > best_score:
                        best_score = score
                        best_child = ch
                assert best_child is not None
                node = best_child
                step(sim, node.move, validate=False, record_history=need_history)  # type: ignore[arg-type]

            # 3. Expansion: add one untried legal move to the tree
            if not sim.done:
                moves = legal_cards(sim)
                children = node.children
                untried = [m for m in moves if m not in children]
                move = choice(untried)
                mover = sim.current_player
                step(sim, move, validate=False, record_history=need_history)

                child = _Node(move=move, parent=node, player_just_moved=mover)
                children[move] = child
                for m in moves:
                    if m in children:
                        children[m].availability += 1
                node = child

            # 4. Rollout: simulate to the end of the hand
            self._playout(sim, rng)

            # Map penalty points (0..26) -> reward in [0, 1] (higher = better)
            rewards = [1.0 - (score * inv_max) for score in sim.scores]

            # 5. Backpropagation: credit each node with the reward of who played that move
            while node is not None:
                node.visits += 1
                if node.player_just_moved is not None:
                    node.total_reward += rewards[node.player_just_moved]
                node = node.parent

        # Pick the most-visited ("robust") legal move at the root
        best_child = max(
            (root.children[m] for m in legal if m in root.children),
            key=lambda ch: ch.visits,
        )
        return best_child.move  # type: ignore[return-value]

    def _playout(self, state: GameState, rng: random.Random) -> None:
        step = HeartsEngine.step
        legal_cards = HeartsEngine.legal_cards
        if self.rollout_agent is None:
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
                step(state, agent.act(obs, mask, rng), validate=False, record_history=True)


class IIMCAgent(Agent):
    """Paired-world Level-1 Recursive Monte Carlo agent (Furtak & Buro / Cazenave)."""

    def __init__(
        self,
        num_worlds: int = 32,
        inner_k: int = 2,
        nested_plies: int = 8,
        *,
        use_match_utility: bool = False,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        pass_iterations: int = 200,
        name: str | None = None,
    ) -> None:
        self.num_worlds = num_worlds
        self.inner_k = inner_k
        self.nested_plies = nested_plies
        self.use_match_utility = use_match_utility
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self.pass_iterations = pass_iterations
        if name is not None:
            self.name = name
        else:
            tags = [f"W={num_worlds}", f"k={inner_k}", f"p={nested_plies}"]
            if use_match_utility:
                tags.append("MatchU")
            if endgame_trick < 13:
                tags.append(f"Maxn@{endgame_trick}")
            self.name = f"IIMC({','.join(tags)})"

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]
        if obs.phase == "pass":
            return c_ismcts_pass_v2_act(
                obs,
                self.pass_iterations,
                0.7,
                use_match_utility=self.use_match_utility,
                nested_k=self.inner_k,
                nested_plies=self.nested_plies,
                seed=rng.randrange(1 << 62),
            )
        return c_iimc_paired_act(
            obs,
            self.num_worlds,
            self.inner_k,
            self.nested_plies,
            use_match_utility=self.use_match_utility,
            endgame_trick=self.endgame_trick,
            endgame_worlds=self.endgame_worlds,
            seed=rng.randrange(1 << 62),
        )


class EndgameWrapperAgent(Agent):
    """Wraps any base agent and hands Tricks >= endgame_trick to C PIMC-Max^n."""

    def __init__(
        self,
        base_agent: Agent,
        *,
        endgame_trick: int = 9,
        endgame_worlds: int = 32,
        use_match_utility: bool = True,
        name: str | None = None,
    ) -> None:
        self.base_agent = base_agent
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self.use_match_utility = use_match_utility
        self.name = name or f"{base_agent.name}+Maxn@{endgame_trick}"

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]
        if obs.phase == "play" and obs.trick_index >= self.endgame_trick:
            return c_pimc_maxn_act(
                obs,
                self.endgame_worlds,
                use_match_utility=self.use_match_utility,
                seed=rng.randrange(1 << 62),
            )
        return self.base_agent.act(obs, legal_mask, rng)
