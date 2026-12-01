"""Level 6: Mini-AlphaZero — Batched Virtual-Loss Neural IS-MCTS (PUCT + PPO-CTDE).

Combines System 1 (our trained PPO-CTDE Actor-Critic) with System 2 (IS-MCTS):
1. PUCT Selection with parent-relative FPU (game-agnostic KataGo/Leela standard):
   weights tree exploration by the Actor's softened prior P(s, a) alongside
   IS-MCTS's availability counter A_v, using the current player's visited sibling
   average Q minus ``fpu_reduction`` for unvisited moves instead of a hardcoded constant.
2. Batched Virtual-Loss Search (Leaf Parallelism):
   descends ``batch_size`` determinized worlds per wave applying a temporary
   virtual loss along in-flight paths so workers diversify, then runs ONE batched
   Actor pass for expansions and ONE batched Critic/Rollout pass for leaf values.
3. Leaf Evaluation (3 selectable modes, zero hardcoded Hearts rules):
   - "critic"  (Flavor A — Pure AlphaZero): finishes the current trick in lockstep
     across the batch to reach an in-distribution trick boundary, then scores all
     4*B imagined hands in a single Critic forward pass — ZERO full rollouts!
   - "rollout" (Flavor B): lockstep batched rollout to hand end with the PPO Actor.
   - "hybrid"  (Flavor C — AlphaGo style): 50/50 blend of Critic value + PPO rollout.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch

from hearts_ai.agents.base import Agent
from hearts_ai.agents.ppo_bot import AnyPPONet
from hearts_ai.c_backend import VecHeartsEnv
from hearts_ai.cards import NUM_CARDS
from hearts_ai.engine import MAX_HAND_POINTS, NUM_PLAYERS, GameState, HeartsEngine, Observation
from hearts_ai.features import (
    NUM_CRITIC_FEATURES,
    NUM_RICH_CRITIC_FEATURES,
    NUM_RICH_STATE_FEATURES,
    NUM_STATE_FEATURES,
    encode_critic_into,
    encode_history_tokens_from_game,
    encode_rich_critic_into,
    encode_rich_state_into,
    encode_state_into,
)


class _PUCTNode:
    """One Information-Set node in the PUCT search tree."""

    __slots__ = (
        "move",
        "parent",
        "player_just_moved",
        "prior",
        "children",
        "visits",
        "total_reward",
        "availability",
    )

    def __init__(
        self,
        move: int | None = None,
        parent: _PUCTNode | None = None,
        player_just_moved: int | None = None,
        prior: float = 1.0,
    ) -> None:
        self.move = move
        self.parent = parent
        self.player_just_moved = player_just_moved
        self.prior = prior
        self.children: dict[int, _PUCTNode] = {}
        self.visits: int = 0
        self.total_reward: float = 0.0
        self.availability: int = 0

    def puct(self, c_puct: float, fpu: float) -> float:
        """AlphaZero PUCT score adapted with IS-MCTS availability A_v."""
        q = (self.total_reward / self.visits) if self.visits > 0 else fpu
        u = c_puct * self.prior * math.sqrt(self.availability) / (1.0 + self.visits)
        return q + u


def _select_compatible_child(
    node: _PUCTNode,
    moves: list[int],
    c_puct: float,
    fpu_reduction: float,
) -> _PUCTNode:
    """Update availability and select best compatible child using parent-relative FPU."""
    children = node.children
    visited_sum = 0.0
    visited_n = 0
    for m in moves:
        ch = children[m]
        ch.availability += 1
        if ch.visits > 0:
            visited_sum += ch.total_reward
            visited_n += ch.visits

    # Game-agnostic FPU: estimate active player's value from visited siblings
    fpu = max(0.0, (visited_sum / visited_n) - fpu_reduction) if visited_n > 0 else 0.5

    best_child: _PUCTNode | None = None
    best_score = -1e9
    for m in moves:
        ch = children[m]
        score = ch.puct(c_puct, fpu)
        if score > best_score:
            best_score = score
            best_child = ch
    assert best_child is not None
    return best_child


class NeuralISMCTSAgent(Agent):
    """Mini-AlphaZero agent fusing a trained Actor-Critic network with batched virtual-loss IS-MCTS."""

    def __init__(
        self,
        net: AnyPPONet,
        *,
        num_iterations: int = 160,
        batch_size: int = 16,
        c_puct: float = 1.5,
        prior_temp: float = 2.0,
        fpu_reduction: float = 0.05,
        virtual_loss: int = 1,
        leaf_mode: str = "critic",
        name: str | None = None,
    ) -> None:
        if leaf_mode not in ("critic", "rollout", "hybrid"):
            raise ValueError(f"Unknown leaf_mode={leaf_mode!r}")
        self.net = net.cpu().eval()
        self.num_iterations = num_iterations
        self.batch_size = max(1, min(batch_size, num_iterations))
        self.c_puct = c_puct
        self.prior_temp = prior_temp
        self.fpu_reduction = fpu_reduction
        self.virtual_loss = max(1, virtual_loss)
        self.leaf_mode = leaf_mode
        self.name = name or f"NeuralISMCTS({leaf_mode},N={num_iterations})"

        self._is_rich = self.net.feature_mode == "rich"
        self._uses_history = getattr(self.net, "uses_history", False)
        self._need_history = self._is_rich or self._uses_history
        self._actor_dim = NUM_RICH_STATE_FEATURES if self._is_rich else NUM_STATE_FEATURES
        self._critic_dim = NUM_RICH_CRITIC_FEATURES if self._is_rich else NUM_CRITIC_FEATURES
        self._encode_actor_into = encode_rich_state_into if self._is_rich else encode_state_into
        self._encode_critic_into = encode_rich_critic_into if self._is_rich else encode_critic_into

    def _actor_logits_batch(self, states: list[GameState], feat_buf: np.ndarray) -> torch.Tensor:
        x_t = torch.from_numpy(feat_buf)
        if not self._uses_history:
            return self.net.actor_logits(x_t)
        toks_list = [encode_history_tokens_from_game(st, st.current_player) for st in states]
        max_len = max(len(t) for t in toks_list)
        tok_arr = np.zeros((len(states), max_len), dtype=np.int64)
        lens = np.empty(len(states), dtype=np.int64)
        for i, tk in enumerate(toks_list):
            tok_arr[i, : len(tk)] = tk
            lens[i] = len(tk)
        return self.net.actor_logits(  # type: ignore[call-arg]
            x_t, hist_toks=torch.from_numpy(tok_arr), hist_lens=torch.from_numpy(lens)
        )

    @torch.inference_mode()
    def _batch_actor_probs(
        self, states: list[GameState], moves_list: list[list[int]]
    ) -> list[dict[int, float]]:
        """Compute softened masked probabilities for a batch of states in ONE forward pass."""
        n = len(states)
        buf = np.empty((n, self._actor_dim), dtype=np.float32)
        enc = self._encode_actor_into
        for i, st in enumerate(states):
            enc(st, st.current_player, buf[i])

        logits = self._actor_logits_batch(states, buf)
        inv_temp = 1.0 / self.prior_temp
        out: list[dict[int, float]] = []
        for i, moves in enumerate(moves_list):
            legal_logits = logits[i, moves] * inv_temp
            probs = torch.softmax(legal_logits, dim=-1).tolist()
            out.append({m: p for m, p in zip(moves, probs)})
        return out

    @torch.inference_mode()
    def _batch_greedy_step(self, states: list[GameState], indices: list[int]) -> None:
        """Advance ``states[i]`` for ``i in indices`` by 1 greedy Actor move in ONE batched pass."""
        need_net: list[int] = []
        forced: list[tuple[int, int]] = []
        legal_lists: list[list[int]] = []

        legal_cards = HeartsEngine.legal_cards
        for idx in indices:
            moves = legal_cards(states[idx])
            if len(moves) == 1:
                forced.append((idx, moves[0]))
            else:
                need_net.append(idx)
                legal_lists.append(moves)

        step = HeartsEngine.step
        rec = self._need_history
        for idx, mv in forced:
            step(states[idx], mv, validate=False, record_history=rec)

        if not need_net:
            return

        n = len(need_net)
        feat_buf = np.empty((n, self._actor_dim), dtype=np.float32)
        mask_buf = np.zeros((n, NUM_CARDS), dtype=np.bool_)
        enc = self._encode_actor_into
        need_states: list[GameState] = []
        for k, idx in enumerate(need_net):
            st = states[idx]
            need_states.append(st)
            enc(st, st.current_player, feat_buf[k])
            for c in legal_lists[k]:
                mask_buf[k, c] = True

        logits = self._actor_logits_batch(need_states, feat_buf)
        logits.masked_fill_(~torch.from_numpy(mask_buf), -1e9)
        acts = logits.argmax(dim=-1).tolist()
        for k, idx in enumerate(need_net):
            step(states[idx], acts[k], validate=False, record_history=rec)

    @torch.inference_mode()
    def _batch_evaluate_critic(self, states: list[GameState]) -> list[list[float]]:
        """Flavor A (batched): score all 4 seats via Critic.

        - For Multi-Player Distributional Critics (``is_multiplayer_critic=True``):
          evaluates EVERY leaf directly (no trick-boundary rollout hack!) in ONE
          (B, critic_dim) forward pass and rotates [me, left, across, right] back
          to absolute seats [0, 1, 2, 3].
        - For legacy single-seat Critics: advances in-progress tricks to a clean
          boundary and evaluates all 4*B seats.
        """
        inv_max = 1.0 / MAX_HAND_POINTS
        if getattr(self.net, "is_multiplayer_critic", False):
            rewards: list[list[float]] = [[0.0, 0.0, 0.0, 0.0] for _ in states]
            alive_idx: list[int] = []
            for i, st in enumerate(states):
                if st.done:
                    rewards[i] = [1.0 - (s * inv_max) for s in st.scores]
                else:
                    alive_idx.append(i)
            if not alive_idx:
                return rewards

            m = len(alive_idx)
            cbuf = np.empty((m, self._critic_dim), dtype=np.float32)
            enc_c = self._encode_critic_into
            for row, idx in enumerate(alive_idx):
                st = states[idx]
                enc_c(st, st.current_player, cbuf[row])
            rel_vals = self.net.critic_values_all(torch.from_numpy(cbuf)).tolist()  # type: ignore[union-attr]
            for row, idx in enumerate(alive_idx):
                me = states[idx].current_player
                rv = rel_vals[row]
                abs_r = [0.0, 0.0, 0.0, 0.0]
                for off in range(NUM_PLAYERS):
                    v = rv[off]
                    abs_r[(me + off) & 3] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
                rewards[idx] = abs_r
            return rewards

        sims = [st.clone(keep_history=self._is_rich) for st in states]
        while True:
            pending = [i for i, st in enumerate(sims) if not st.done and st.current_trick]
            if not pending:
                break
            self._batch_greedy_step(sims, pending)

        rewards = [[0.0, 0.0, 0.0, 0.0] for _ in sims]
        alive_idx = []
        for i, st in enumerate(sims):
            if st.done:
                rewards[i] = [1.0 - (s * inv_max) for s in st.scores]
            else:
                alive_idx.append(i)

        if not alive_idx:
            return rewards

        m = len(alive_idx)
        if self.net.is_asymmetric:
            cbuf = np.empty((m * NUM_PLAYERS, self._critic_dim), dtype=np.float32)
            enc_c = self._encode_critic_into
            row = 0
            for idx in alive_idx:
                st = sims[idx]
                for p in range(NUM_PLAYERS):
                    enc_c(st, p, cbuf[row])
                    row += 1
            cx_t = torch.from_numpy(cbuf)
            if hasattr(self.net, "critic_net"):
                rem_vals = self.net.critic_net(cx_t).squeeze(-1).tolist()
            else:
                rem_vals = self.net.critic_head(self.net.critic_enc(cx_t)).squeeze(-1).tolist()
        else:
            abuf = np.empty((m * NUM_PLAYERS, self._actor_dim), dtype=np.float32)
            enc_a = self._encode_actor_into
            row = 0
            for idx in alive_idx:
                st = sims[idx]
                for p in range(NUM_PLAYERS):
                    enc_a(st, p, abuf[row])
                    row += 1
            _, vals = self.net(torch.from_numpy(abuf))
            rem_vals = vals.tolist()

        row = 0
        for idx in alive_idx:
            sc = sims[idx].scores
            out_r = [0.0, 0.0, 0.0, 0.0]
            for p in range(NUM_PLAYERS):
                r = 1.0 - (sc[p] * inv_max) + rem_vals[row]
                out_r[p] = 0.0 if r < 0.0 else (1.0 if r > 1.0 else r)
                row += 1
            rewards[idx] = out_r
        return rewards

    @torch.inference_mode()
    def _batch_evaluate_rollout(self, states: list[GameState]) -> list[list[float]]:
        """Flavor B (batched): lockstep playout of all B leaves to Trick 13."""
        sims = [st.clone(keep_history=self._is_rich) for st in states]
        while True:
            pending = [i for i, st in enumerate(sims) if not st.done]
            if not pending:
                break
            self._batch_greedy_step(sims, pending)
        inv_max = 1.0 / MAX_HAND_POINTS
        return [[1.0 - (s * inv_max) for s in st.scores] for st in sims]

    def _batch_evaluate_leaves(self, states: list[GameState]) -> list[list[float]]:
        if self.leaf_mode == "critic":
            return self._batch_evaluate_critic(states)
        if self.leaf_mode == "rollout":
            return self._batch_evaluate_rollout(states)
        rc = self._batch_evaluate_critic(states)
        rr = self._batch_evaluate_rollout(states)
        return [[0.5 * a + 0.5 * b for a, b in zip(c, r)] for c, r in zip(rc, rr)]

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        root = _PUCTNode()
        worlds = HeartsEngine.determinize_batch(
            obs, rng, self.num_iterations, keep_history=self._need_history
        )

        # Expand root once up front so wave 0 immediately uses Actor priors
        root_probs = self._batch_actor_probs([worlds[0]], [legal])[0]
        me = obs.player
        for m in legal:
            root.children[m] = _PUCTNode(
                move=m, parent=root, player_just_moved=me, prior=root_probs[m]
            )

        step = HeartsEngine.step
        legal_cards = HeartsEngine.legal_cards
        rec = self._need_history
        c_puct = self.c_puct
        fpu_red = self.fpu_reduction
        vloss = self.virtual_loss
        bs = self.batch_size

        for start in range(0, self.num_iterations, bs):
            wave = worlds[start : start + bs]
            w_count = len(wave)
            leaf_nodes: list[_PUCTNode] = [root] * w_count
            vloss_paths: list[list[_PUCTNode]] = [[] for _ in range(w_count)]
            need_expand: list[tuple[int, _PUCTNode, GameState, list[int]]] = []

            # 1. Selection with virtual loss so parallel worlds spread across branches
            for w_idx, sim in enumerate(wave):
                node = root
                path = vloss_paths[w_idx]
                while not sim.done:
                    moves = legal_cards(sim)
                    children = node.children
                    if any(m not in children for m in moves):
                        need_expand.append((w_idx, node, sim, moves))
                        break

                    child = _select_compatible_child(node, moves, c_puct, fpu_red)
                    child.visits += vloss
                    path.append(child)
                    step(sim, child.move, validate=False, record_history=rec)  # type: ignore[arg-type]
                    node = child
                    if node.visits == vloss:
                        break
                leaf_nodes[w_idx] = node

            # 2. ONE batched Actor forward pass for all wave frontiers needing priors
            if need_expand:
                exp_states = [item[2] for item in need_expand]
                exp_moves = [item[3] for item in need_expand]
                probs_batch = self._batch_actor_probs(exp_states, exp_moves)
                for (w_idx, node, sim, moves), probs in zip(need_expand, probs_batch):
                    mover = sim.current_player
                    children = node.children
                    for m in moves:
                        if m not in children:
                            children[m] = _PUCTNode(
                                move=m, parent=node, player_just_moved=mover, prior=probs[m]
                            )
                    child = _select_compatible_child(node, moves, c_puct, fpu_red)
                    child.visits += vloss
                    vloss_paths[w_idx].append(child)
                    step(sim, child.move, validate=False, record_history=rec)  # type: ignore[arg-type]
                    leaf_nodes[w_idx] = child

            # 3. ONE batched leaf evaluation across the entire wave
            rewards_batch = self._batch_evaluate_leaves(wave)

            # 4. Revert virtual losses and backpropagate true leaf rewards
            for w_idx in range(w_count):
                for vn in vloss_paths[w_idx]:
                    vn.visits -= vloss
                rewards = rewards_batch[w_idx]
                node = leaf_nodes[w_idx]
                while node is not None:
                    node.visits += 1
                    if node.player_just_moved is not None:
                        node.total_reward += rewards[node.player_just_moved]
                    node = node.parent

        # Pick the most-visited ("robust") root action
        best_child = max(
            (root.children[m] for m in legal if m in root.children),
            key=lambda ch: ch.visits,
        )
        return best_child.move  # type: ignore[return-value]


class NeuralRolloutAgent(Agent):
    """Level 6 (Batched Neural Policy-Improvement): Lockstep Paired MC with PPO Rollouts.

    Tests every legal move across the exact same K determinized worlds, simulating
    all K * len(legal) worlds in lockstep with pre-allocated NumPy feature/mask
    buffers so PyTorch runs ONE batched forward pass per remaining ply.
    """

    def __init__(
        self,
        net: AnyPPONet,
        *,
        num_determinizations: int = 20,
        name: str | None = None,
    ) -> None:
        self.net = net.cpu().eval()
        self.num_determinizations = num_determinizations
        self.name = name or f"L6-NeuralMC(K={num_determinizations})"
        self._is_rich = self.net.feature_mode == "rich"
        self._actor_dim = NUM_RICH_STATE_FEATURES if self._is_rich else NUM_STATE_FEATURES
        self._encode_actor_into = encode_rich_state_into if self._is_rich else encode_state_into

    @torch.inference_mode()
    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        me = obs.player
        k = self.num_determinizations
        m = len(legal)
        n_sims = k * m
        fmode = 1 if self._is_rich else 0

        # Sample K worlds in C, replicate across all M candidate moves, and apply first action
        base_env = VecHeartsEnv(k)
        base_env.determinize_from_obs(
            obs, rng.randrange(1 << 62), include_history=self._is_rich
        )
        sim_env = VecHeartsEnv(n_sims)
        sim_env.replicate_for_actions(base_env, legal)

        feat_buf = np.empty((n_sims, self._actor_dim), dtype=np.float32)
        mask_buf = np.empty((n_sims, NUM_CARDS), dtype=np.bool_)
        legal_counts = np.empty(n_sims, dtype=np.int32)
        first_legal = np.empty(n_sims, dtype=np.int32)
        chosen = np.empty(n_sims, dtype=np.int32)

        # Lockstep C-backed rollout: zero Python loops over worlds!
        remaining_plies = (13 * 4) - (obs.trick_index * 4 + len(obs.current_trick)) - 1
        for _ in range(remaining_plies):
            sim_env.encode_and_mask(
                feature_mode=fmode,
                out_obs=feat_buf,
                out_mask=mask_buf,
                out_legal_counts=legal_counts,
                out_first_legal=first_legal,
            )
            chosen[:] = first_legal
            need_idx = np.flatnonzero(legal_counts > 1)
            if need_idx.size > 0:
                x_t = torch.from_numpy(feat_buf[need_idx])
                m_t = torch.from_numpy(mask_buf[need_idx])
                logits = self.net.actor_logits(x_t).masked_fill_(~m_t, -1e9)
                chosen[need_idx] = logits.argmax(dim=-1).numpy().astype(np.int32)
            sim_env.step(chosen)

        scores, _, _, _ = sim_env.get_scores_and_meta()
        # Reshape (K, M) and sum my score over K worlds for each candidate action
        my_totals = scores[:, me].reshape(k, m).sum(axis=0)
        return legal[int(np.argmin(my_totals))]
