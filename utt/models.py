"""Suit- & Rank-Power-Equivariant DeepSets Models (`UTTValueNet`, `UTTPolicyNet`)
and `UTTHeartsZeroShotAgent` for evaluating UTT strictly zero-shot against Hearts bots.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from hearts_ai.agents.base import Agent
from hearts_ai.engine import Observation
from utt.c_backend import (
    UTT_PC_DIM,
    UTT_PG_DIM,
    UTT_PS_DIM,
    UTT_VC_DIM,
    UTT_VG_DIM,
    UTT_VS_DIM,
    c_utt_p_floats,
    c_utt_pass_plan,
    c_utt_puct_act,
    c_utt_v_floats,
    hearts_obs_to_utt_obs,
)
from utt.rules import HEARTS_RULES, TrickRules


def _screlu(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0).square()


def _pack_layers(layers: list[nn.Linear], expected_floats: int) -> np.ndarray:
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for fc in layers:
            parts.append(fc.weight.detach().cpu().numpy().astype(np.float32).reshape(-1))
            parts.append(fc.bias.detach().cpu().numpy().astype(np.float32).reshape(-1))
    flat = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)
    if flat.size != expected_floats:
        raise ValueError(f"Expected {expected_floats} floats, got {flat.size}")
    return flat


class UTTValueNet(nn.Module):
    """Exact Suit- & Rank-Power-Invariant DeepSets Omniscient Value Net (33,300 floats)."""

    def __init__(self) -> None:
        super().__init__()
        self.card_fc = nn.Linear(UTT_VC_DIM, 48)
        self.suit_fc = nn.Linear(48 + UTT_VS_DIM, 32)
        self.glob_fc1 = nn.Linear(32 * 4 + UTT_VG_DIM, 128)
        self.glob_fc2 = nn.Linear(128, 64)
        self.head_val = nn.Linear(64, 4)

    def trunk(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor) -> torch.Tensor:
        # xc: (B, 52, 20), xs: (B, 4, 18), xg: (B, 40)
        active = xc[..., 19:20]  # (B, 52, 1) -> 1 for in-hand/trick cards, 0 for completed
        c_emb = _screlu(self.card_fc(xc)) * active  # (B, 52, 48)
        suit_pool = c_emb.view(-1, 4, 13, 48).sum(dim=2) * (1.0 / 13.0)  # (B, 4, 48)
        s_emb = _screlu(self.suit_fc(torch.cat([suit_pool, xs], dim=-1)))  # (B, 4, 32)

        s_sum = s_emb.mean(dim=1)                  # (B, 32)
        s_max = s_emb.max(dim=1).values            # (B, 32)
        is_trump = xs[..., 0:1]                    # (B, 4, 1)
        is_led = xs[..., 1:2]                      # (B, 4, 1)
        trump_emb = (s_emb * is_trump).sum(dim=1)  # (B, 32)
        led_emb = (s_emb * is_led).sum(dim=1)      # (B, 32)

        g_in = torch.cat([s_sum, s_max, trump_emb, led_emb, xg], dim=-1)  # (B, 168)
        h1 = _screlu(self.glob_fc1(g_in))
        return _screlu(self.glob_fc2(h1))          # (B, 64)

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor) -> torch.Tensor:
        return self.head_val(self.trunk(xc, xs, xg))

    def export_flat_weights(self) -> np.ndarray:
        return _pack_layers(
            [self.card_fc, self.suit_fc, self.glob_fc1, self.glob_fc2, self.head_val],
            c_utt_v_floats(),
        )


class UTTPolicyNet(nn.Module):
    """Exact Suit- & Rank-Power-Equivariant DeepSets Info-Set Policy Net (37,841 floats)."""

    def __init__(self) -> None:
        super().__init__()
        self.card_fc = nn.Linear(UTT_PC_DIM, 48)
        self.suit_fc = nn.Linear(48 + UTT_PS_DIM, 32)
        self.glob_fc1 = nn.Linear(32 * 4 + UTT_PG_DIM, 128)
        self.glob_fc2 = nn.Linear(128, 64)
        self.act_fc1 = nn.Linear(48 + 32 + 64, 32)
        self.act_fc2 = nn.Linear(32, 1)

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor) -> torch.Tensor:
        # xc: (B, 52, 24), xs: (B, 4, 16), xg: (B, 40) -> logits (B, 52)
        bsz = xc.shape[0]
        c_emb = _screlu(self.card_fc(xc))  # (B, 52, 48)
        suit_pool = c_emb.view(bsz, 4, 13, 48).sum(dim=2) * (1.0 / 13.0)  # (B, 4, 48)
        s_emb = _screlu(self.suit_fc(torch.cat([suit_pool, xs], dim=-1)))  # (B, 4, 32)

        s_sum = s_emb.mean(dim=1)
        s_max = s_emb.max(dim=1).values
        trump_emb = (s_emb * xs[..., 0:1]).sum(dim=1)
        led_emb = (s_emb * xs[..., 1:2]).sum(dim=1)

        g_in = torch.cat([s_sum, s_max, trump_emb, led_emb, xg], dim=-1)
        h2 = _screlu(self.glob_fc2(_screlu(self.glob_fc1(g_in))))  # (B, 64)

        # Broadcast suit & global context to each of the 52 cards
        s_exp = s_emb.unsqueeze(2).expand(bsz, 4, 13, 32).reshape(bsz, 52, 32)
        g_exp = h2.unsqueeze(1).expand(bsz, 52, 64)
        a_in = torch.cat([c_emb, s_exp, g_exp], dim=-1)  # (B, 52, 144)
        logits = self.act_fc2(_screlu(self.act_fc1(a_in))).squeeze(-1)  # (B, 52)
        return logits

    def export_flat_weights(self) -> np.ndarray:
        return _pack_layers(
            [self.card_fc, self.suit_fc, self.glob_fc1, self.glob_fc2, self.act_fc1, self.act_fc2],
            c_utt_p_floats(),
        )


def save_utt_checkpoint(
    path: str | Path,
    v_net: UTTValueNet,
    p_net: UTTPolicyNet,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": "utt_deepsets_v1",
        "v_flat": v_net.export_flat_weights(),
        "v_state_dict": {k: v.detach().cpu() for k, v in v_net.state_dict().items()},
        "p_flat": p_net.export_flat_weights(),
        "p_state_dict": {k: v.detach().cpu() for k, v in p_net.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


class UTTHeartsZeroShotAgent(Agent):
    """Wraps a Universal Trick-Taking model to play Standard Hearts strictly zero-shot."""

    def __init__(
        self,
        v_flat: np.ndarray | None,
        p_flat: np.ndarray | None,
        *,
        rules: TrickRules = HEARTS_RULES,
        num_iterations: int = 800,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        pass_worlds: int = 24,
        endgame_trick: int = 9,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> None:
        self.v_flat = None if v_flat is None else np.ascontiguousarray(v_flat, dtype=np.float32)
        self.p_flat = None if p_flat is None else np.ascontiguousarray(p_flat, dtype=np.float32)
        self.rules = rules
        self.num_iterations = int(num_iterations)
        self.c_puct = float(c_puct)
        self.fpu_reduction = float(fpu_reduction)
        self.pass_worlds = int(pass_worlds)
        self.endgame_trick = int(endgame_trick)
        self.endgame_worlds = int(endgame_worlds)
        self._cached_pass_plan: list[int] = []
        self.name = name or (
            "UTT-ZeroShot(Solo)" if num_iterations <= 0 else f"UTT-ZeroShot(N={num_iterations})"
        )

    def act(self, obs: Observation, legal_mask: list[bool], rng: random.Random) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        u_obs = hearts_obs_to_utt_obs(obs, self.rules)
        if obs.phase == "pass":
            if not obs.pending_pass:
                self._cached_pass_plan = c_utt_pass_plan(
                    u_obs, self.v_flat, num_worlds=self.pass_worlds, seed=rng.randrange(1 << 62)
                )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            self._cached_pass_plan = c_utt_pass_plan(
                u_obs, self.v_flat, num_worlds=self.pass_worlds, seed=rng.randrange(1 << 62)
            )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            return legal[0]

        mv = c_utt_puct_act(
            u_obs,
            self.v_flat,
            self.p_flat,
            self.num_iterations,
            c_puct=self.c_puct,
            fpu_reduction=self.fpu_reduction,
            endgame_trick=self.endgame_trick,
            endgame_worlds=self.endgame_worlds,
            seed=rng.randrange(1 << 62),
        )
        return mv if mv in legal else legal[0]

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> UTTHeartsZeroShotAgent:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return cls(ckpt["v_flat"], ckpt["p_flat"], **kwargs)
