"""Level 5: True DouZero (Deep Monte Carlo) with Chronological Play-History GRU.

100% general episodic hidden-info game pattern (Zha et al., ICML 2021):
  - Chronological Play-History GRU: encodes every trick-play event in exact order
    as Emb(card) + Emb(rel_actor) + Emb(pos_in_trick) + Emb(led_suit) -> 128-d memory.
  - Residual State Trunk: combines 497-d public/hand state + 128-d GRU memory -> 512-d.
  - Factored Action-Conditioned Q-Head: scores Q(s, a) = expected final normalized score
    (plus auxiliary tail/moon logit) for ALL legal actions via shared phase-aware card
    embeddings, handling BOTH 3-card sequential passing AND trick play in one network!
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hearts_ai.agents.base import Agent
from hearts_ai.c_backend import PV2_P_IN, c_encode_pv2_p_obs, c_pimc_maxn_act
from hearts_ai.cards import NUM_CARDS
from hearts_ai.engine import Observation


class DouZeroGRUNet(nn.Module):
    """Action-Conditioned Deep Monte Carlo Q-Network with Chronological Trick-History GRU."""

    def __init__(
        self,
        state_dim: int = PV2_P_IN,
        tok_dim: int = 64,
        gru_dim: int = 128,
        hidden_dim: int = 512,
        act_dim: int = 128,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.tok_dim = tok_dim
        self.gru_dim = gru_dim
        self.hidden_dim = hidden_dim
        self.act_dim = act_dim

        # Chronological play-event embeddings
        self.emb_card = nn.Embedding(NUM_CARDS, tok_dim)
        self.emb_actor = nn.Embedding(4, tok_dim)
        self.emb_pos = nn.Embedding(4, tok_dim)
        self.emb_led = nn.Embedding(4, tok_dim)
        self.gru = nn.GRU(tok_dim, gru_dim, num_layers=1, batch_first=True)

        # Residual state encoder over [obs_497, h_gru_128]
        self.in_proj = nn.Linear(state_dim + gru_dim, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.res1_a = nn.Linear(hidden_dim, hidden_dim)
        self.res1_ln = nn.LayerNorm(hidden_dim)
        self.res1_b = nn.Linear(hidden_dim, hidden_dim)
        self.res2_a = nn.Linear(hidden_dim, hidden_dim)
        self.res2_ln = nn.LayerNorm(hidden_dim)
        self.res2_b = nn.Linear(hidden_dim, hidden_dim)
        self.state_to_q = nn.Linear(hidden_dim, act_dim)

        # Phase-separated action embeddings: [0..51]=play card c, [52..103]=pass card c
        self.act_emb = nn.Embedding(2 * NUM_CARDS, act_dim)
        self.q_mlp1 = nn.Linear(act_dim, act_dim)
        self.q_out = nn.Linear(act_dim, 2)  # [E[score / 26], tail_moon_logit]

    def embed_play_tokens(
        self,
        card_ids: torch.Tensor,
        rel_actors: torch.Tensor,
        pos_in_trick: torch.Tensor,
        led_suits: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.emb_card(card_ids)
            + self.emb_actor(rel_actors)
            + self.emb_pos(pos_in_trick)
            + self.emb_led(led_suits)
        )

    def gru_step(
        self,
        h: torch.Tensor,
        card_ids: torch.Tensor,
        rel_actors: torch.Tensor,
        pos_in_trick: torch.Tensor,
        led_suits: torch.Tensor,
    ) -> torch.Tensor:
        """Advance GRU by 1 chronological play step: h shape (1, N, gru_dim)."""
        tok = self.embed_play_tokens(card_ids, rel_actors, pos_in_trick, led_suits).unsqueeze(1)
        _, h_next = self.gru(tok, h)
        return h_next

    def encode_state(self, obs: torch.Tensor, h_gru: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, h_gru], dim=-1)
        h = F.silu(self.in_ln(self.in_proj(x)))
        h = h + self.res1_b(F.silu(self.res1_ln(self.res1_a(h))))
        h = h + self.res2_b(F.silu(self.res2_ln(self.res2_a(h))))
        return F.silu(self.state_to_q(h))

    def q_all_actions(
        self, obs: torch.Tensor, h_gru: torch.Tensor, phase: torch.Tensor
    ) -> torch.Tensor:
        """Score ALL 52 candidate cards for each state -> shape (B, 52, 2).

        phase: int64 tensor of shape (B,) with 0=play, 1=pass.
        """
        h_q = self.encode_state(obs, h_gru)  # (B, act_dim)
        # Gather phase-appropriate 52-card embedding bank: play=[0:52], pass=[52:104]
        w = self.act_emb.weight  # (104, act_dim)
        a_play = w[:NUM_CARDS]  # (52, act_dim)
        a_pass = w[NUM_CARDS:]  # (52, act_dim)
        is_pass = (phase == 1).view(-1, 1, 1)
        a_bank = torch.where(is_pass, a_pass.unsqueeze(0), a_play.unsqueeze(0))  # (B, 52, act_dim)

        h_exp = h_q.unsqueeze(1)
        inter = F.silu(self.q_mlp1(h_exp * a_bank + h_exp + a_bank))
        return self.q_out(inter)  # (B, 52, 2)

    def q_taken_actions(
        self,
        obs: torch.Tensor,
        h_gru: torch.Tensor,
        phase: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Score ONLY the taken action per state (52x faster for training!) -> shape (B, 2)."""
        h_q = self.encode_state(obs, h_gru)  # (B, act_dim)
        act_idx = phase * NUM_CARDS + actions
        a_vec = self.act_emb(act_idx)  # (B, act_dim)
        inter = F.silu(self.q_mlp1(h_q * a_vec + h_q + a_vec))
        return self.q_out(inter)  # (B, 2)


def _extract_obs_history_tensors(
    obs: Observation,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build exact chronological play sequence tensors (matching C hist_player/hist_card)."""
    cards: list[int] = []
    rel_actors: list[int] = []
    positions: list[int] = []
    led_suits: list[int] = []

    me = obs.player
    for trick in obs.trick_history:
        if not trick:
            continue
        l_suit = trick[0][1] // 13
        for pos, (seat, c) in enumerate(trick):
            cards.append(c)
            rel_actors.append((seat - me) & 3)
            positions.append(pos)
            led_suits.append(l_suit)

    if obs.current_trick:
        l_suit = obs.current_trick[0][1] // 13
        for pos, (seat, c) in enumerate(obs.current_trick):
            cards.append(c)
            rel_actors.append((seat - me) & 3)
            positions.append(pos)
            led_suits.append(l_suit)

    if not cards:
        return None
    return (
        torch.tensor([cards], dtype=torch.long),
        torch.tensor([rel_actors], dtype=torch.long),
        torch.tensor([positions], dtype=torch.long),
        torch.tensor([led_suits], dtype=torch.long),
    )


class DouZeroAgent(Agent):
    """Level 5 DouZero-GRU Agent (with optional Trick-9 exact Max^n endgame solver)."""

    def __init__(
        self,
        net: DouZeroGRUNet,
        *,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> None:
        self.net = net.eval().to("cpu")
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        if name is not None:
            self.name = name
        elif endgame_trick < 13:
            self.name = f"L5-DouZero-GRU+Maxn@{endgame_trick}"
        else:
            self.name = "L5-DouZero-GRU(Solo)"

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        if obs.phase == "play" and self.endgame_trick < 13 and obs.trick_index >= self.endgame_trick:
            eg = c_pimc_maxn_act(
                obs,
                num_worlds=self.endgame_worlds,
                use_match_utility=False,
                seed=rng.randrange(1 << 62),
            )
            if eg in legal:
                return eg

        obs_vec = torch.from_numpy(c_encode_pv2_p_obs(obs)).unsqueeze(0)
        phase_t = torch.tensor([1 if obs.phase == "pass" else 0], dtype=torch.long)

        with torch.inference_mode():
            hist = _extract_obs_history_tensors(obs)
            if hist is None:
                h_gru = torch.zeros((1, self.net.gru_dim), dtype=torch.float32)
            else:
                toks = self.net.embed_play_tokens(*hist)  # (1, T, tok_dim)
                _, h_n = self.net.gru(toks)  # (1, 1, gru_dim)
                h_gru = h_n.squeeze(0)  # (1, gru_dim)
            q_all = self.net.q_all_actions(obs_vec, h_gru, phase_t)[0, :, 0]  # (52,)

        best_c = min(legal, key=lambda c: float(q_all[c].item()))
        return int(best_c)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> DouZeroAgent:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        net = DouZeroGRUNet(
            state_dim=cfg.get("state_dim", PV2_P_IN),
            tok_dim=cfg.get("tok_dim", 64),
            gru_dim=cfg.get("gru_dim", 128),
            hidden_dim=cfg.get("hidden_dim", 512),
            act_dim=cfg.get("act_dim", 128),
        )
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, endgame_trick=endgame_trick, endgame_worlds=endgame_worlds, name=name)
