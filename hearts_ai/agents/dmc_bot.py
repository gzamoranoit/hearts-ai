"""Level 4/5: Deep Monte Carlo (DMC) Q-Network + 286-Combo Post-Pass Value Head.

Inspired by DouZero (Zha et al., ICML 2021) — 100% game-agnostic core:
- ``q_head(obs_289) -> (B, 52, 4)`` predicts the expected end-of-hand scores
  (normalized by 1/26) for all 4 seats ``[me, left, across, right]`` for every
  legal card ``a in 0..51``, trained directly by MSE on true Monte Carlo outcomes.
- ``vpass_head([kept_10, passed_3, pass_dir]) -> (B, 4)`` optionally scores all
  C(13, 3) = 286 candidate 3-card pass sets in one batched ~0.15 ms forward pass,
  allowing direct apples-to-apples comparison of 100%-general sequential passing
  vs 286-combo group passing on the exact same checkpoint!
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from hearts_ai.agents.base import Agent
from hearts_ai.c_backend import c_pimc_maxn_act
from hearts_ai.cards import NUM_CARDS
from hearts_ai.engine import Observation
from hearts_ai.features import (
    NUM_PASS_STATE_FEATURES,
    NUM_VPASS_FEATURES,
    encode_pass_state,
    encode_vpass_batch,
)


class _ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.act(self.norm1(x)))
        h = self.fc2(self.act(self.norm2(h)))
        return x + h


class DMCNet(nn.Module):
    """4-Player Deep Monte Carlo Q-Network + Companion 286-Combo Pass Evaluator."""

    def __init__(
        self,
        obs_dim: int = NUM_PASS_STATE_FEATURES,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        vpass_dim: int = NUM_VPASS_FEATURES,
        vpass_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.vpass_dim = vpass_dim
        self.vpass_hidden = vpass_hidden

        self.in_proj = nn.Linear(obs_dim, hidden_dim)
        self.blocks = nn.ModuleList([_ResBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.act = nn.SiLU()
        # Predicts 4-player expected final hand scores (pts/26) for every card 0..51
        self.q_head = nn.Linear(hidden_dim, NUM_CARDS * 4)

        # Companion post-pass hand evaluator: [kept_10(52), passed_3(52), pass_dir(4)] -> 4p scores
        self.vpass_net = nn.Sequential(
            nn.Linear(vpass_dim, vpass_hidden),
            nn.LayerNorm(vpass_hidden),
            nn.SiLU(),
            nn.Linear(vpass_hidden, vpass_hidden // 2),
            nn.LayerNorm(vpass_hidden // 2),
            nn.SiLU(),
            nn.Linear(vpass_hidden // 2, 4),
        )

    def forward_q(self, obs: torch.Tensor) -> torch.Tensor:
        """Return ``(B, 52, 4)`` predicted seat-relative hand scores in ~[0, 1]."""
        h = self.in_proj(obs)
        for blk in self.blocks:
            h = blk(h)
        h = self.act(self.out_norm(h))
        return self.q_head(h).view(-1, NUM_CARDS, 4)

    def forward_vpass(self, x_vpass: torch.Tensor) -> torch.Tensor:
        """Return ``(B, 4)`` predicted seat-relative hand scores for post-pass hands."""
        return self.vpass_net(x_vpass)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward_q(obs)


def _match_utility_from_q4(
    q4_pts: np.ndarray,
    match_scores_rel: np.ndarray,
    target: int = 100,
) -> np.ndarray:
    """Convert predicted 4-player hand points ``(M, 4)`` into late-match utility ``(M,)``."""
    proj = match_scores_rel[None, :] + q4_pts  # (M, 4), col 0 is me
    max_s = proj.max(axis=1)
    min_s = proj.min(axis=1)
    tau = np.maximum(12.0, 16.0 + 0.14 * np.maximum(0.0, target - max_s))
    logits = -(proj - min_s[:, None]) / tau[:, None]
    w = np.exp(logits)
    p_win_me = w[:, 0] / w.sum(axis=1)
    # Stronger bonus when projected to end match cleanly in 1st place
    ends = max_s >= target
    sole_win = ends & (proj[:, 0] <= min_s + 0.5)
    util = p_win_me + 0.35 * sole_win.astype(np.float32) - 0.01 * q4_pts[:, 0]
    return util


class DMCAgent(Agent):
    """Inference wrapper for a trained ``DMCNet`` with optional 286-combo pass & Max^n endgame."""

    def __init__(
        self,
        net: DMCNet,
        *,
        use_group_pass: bool = True,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        match_threshold: int = 101,
        device: str = "cpu",
        name: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.net = net.to(self.device)
        self.net.eval()
        self.use_group_pass = use_group_pass
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self.match_threshold = match_threshold
        self._cached_pass_plan: list[int] = []

        if name is not None:
            self.name = name
        else:
            tags = ["286Pass" if use_group_pass else "SeqPass"]
            if endgame_trick < 13:
                tags.append(f"Maxn@{endgame_trick}")
            if match_threshold <= 100:
                tags.append(f"Match@{match_threshold}")
            self.name = f"DMC({','.join(tags)})"

    def _choose_group_pass_plan(self, obs: Observation) -> list[int]:
        feats, combos = encode_vpass_batch(obs.hand, obs.pass_direction)
        with torch.inference_mode():
            x = torch.from_numpy(feats).to(self.device)
            pred_4p = self.net.forward_vpass(x).cpu().numpy()  # (286, 4)
        if (
            self.match_threshold <= 100
            and obs.match_scores is not None
            and max(obs.match_scores) >= self.match_threshold
        ):
            p = obs.player
            ms_rel = np.array(
                [obs.match_scores[(p + off) & 3] for off in range(4)],
                dtype=np.float32,
            )
            util = _match_utility_from_q4(pred_4p * 26.0, ms_rel)
            best_idx = int(np.argmax(util))
        else:
            # Minimize predicted points for ME (col 0)
            best_idx = int(np.argmin(pred_4p[:, 0]))
        return [int(c) for c in combos[best_idx]]

    def act(
        self,
        obs: Observation,
        legal_mask: list[bool],
        rng: random.Random,
    ) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        # Passing phase: either 286-combo group evaluator OR 100% general sequential Q(obs)
        if obs.phase == "pass" and self.use_group_pass:
            if not obs.pending_pass:
                self._cached_pass_plan = self._choose_group_pass_plan(obs)
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            # Fallback if called mid-pass without fresh plan
            self._cached_pass_plan = self._choose_group_pass_plan(obs)
            for c in self._cached_pass_plan:
                if c in legal:
                    return c

        # Optional compiled C PIMC-Max^n exact endgame solver on Tricks >= endgame_trick
        if obs.phase == "play" and obs.trick_index >= self.endgame_trick:
            use_mu = (
                self.match_threshold <= 100
                and obs.match_scores is not None
                and max(obs.match_scores) >= self.match_threshold
            )
            return c_pimc_maxn_act(
                obs,
                self.endgame_worlds,
                use_match_utility=use_mu,
                seed=rng.randrange(1 << 62),
            )

        state_vec = encode_pass_state(obs)
        with torch.inference_mode():
            x = torch.from_numpy(state_vec).unsqueeze(0).to(self.device)
            q4 = self.net.forward_q(x)[0].cpu().numpy()  # (52, 4)

        legal_arr = np.asarray(legal, dtype=np.int64)
        q_legal = q4[legal_arr]  # (L, 4)

        if (
            obs.phase == "play"
            and self.match_threshold <= 100
            and obs.match_scores is not None
            and max(obs.match_scores) >= self.match_threshold
        ):
            p = obs.player
            ms_rel = np.array(
                [obs.match_scores[(p + off) & 3] for off in range(4)],
                dtype=np.float32,
            )
            util = _match_utility_from_q4(q_legal * 26.0, ms_rel)
            return int(legal_arr[int(np.argmax(util))])

        # Minimize my predicted final hand score (col 0)
        return int(legal_arr[int(np.argmin(q_legal[:, 0]))])

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "arch": "dmc_v1",
            "obs_dim": self.net.obs_dim,
            "hidden_dim": self.net.hidden_dim,
            "num_blocks": self.net.num_blocks,
            "vpass_dim": self.net.vpass_dim,
            "vpass_hidden": self.net.vpass_hidden,
            "state_dict": self.net.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        use_group_pass: bool = True,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        match_threshold: int = 101,
        device: str = "cpu",
        name: str | None = None,
    ) -> DMCAgent:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        net = DMCNet(
            obs_dim=int(ckpt.get("obs_dim", NUM_PASS_STATE_FEATURES)),
            hidden_dim=int(ckpt.get("hidden_dim", 384)),
            num_blocks=int(ckpt.get("num_blocks", 2)),
            vpass_dim=int(ckpt.get("vpass_dim", NUM_VPASS_FEATURES)),
            vpass_hidden=int(ckpt.get("vpass_hidden", 256)),
        )
        net.load_state_dict(ckpt["state_dict"])
        return cls(
            net,
            use_group_pass=use_group_pass,
            endgame_trick=endgame_trick,
            endgame_worlds=endgame_worlds,
            match_threshold=match_threshold,
            device=device,
            name=name,
        )
