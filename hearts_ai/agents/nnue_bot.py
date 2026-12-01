"""Level 4: Pure-C Stockfish-NNUE-Style Sparse Value Net inside C IS-MCTS.

100% general hidden-info game pattern:
- Tiny 2-layer ReLU MLP (376 -> 64 -> 64 -> 4, ~28.5k floats = 114 KB, fits in L1 cache!)
- Trains on MPS in ~2-3 seconds per round from pure-C self-play hands.
- At play time, exports weights to a flat float32 array executed directly inside C
  IS-MCTS via sparse bitboard vector-adds (~300 ns/leaf, zero Python/PyTorch overhead!)
  and evaluates all C(13,3)=286 pass combos in ~2-3 ms in C!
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
from hearts_ai.c_backend import (
    NNUE_IN,
    PV2_P_IN,
    PV2_PASS_IN,
    PV2_V_OUT,
    PV3_P_IN,
    PV3_V_IN,
    PV3_V_OUT,
    c_ismcts_nnue_act,
    c_nnue_pass_plan,
    c_nnue_total_floats,
    c_puct_nnue_act,
    c_puct_pv2_act,
    c_puct_pv2_belief_act,
    c_puct_pv3_act,
    c_pv_p_floats,
    c_pv_pass_plan,
    c_pv_v_floats,
    c_pv2_b_floats,
    c_pv2_p_floats,
    c_pv2_pass_floats,
    c_pv2_pass_plan,
    c_pv2_policy_act,
    c_pv2_v_floats,
    c_pv3_p_bytes,
    c_pv3_pass_plan,
    c_pv3_policy_act,
    c_pv3_v_bytes,
)
from hearts_ai.cards import NUM_CARDS
from hearts_ai.engine import Observation
from hearts_ai.features import NUM_PASS_STATE_FEATURES, encode_pass_state


class NNUEValueNet(nn.Module):
    """Tiny Omniscient Perfect-Information Value Net (376 -> 64 -> 64 -> 4)."""

    def __init__(self, in_dim: int = NNUE_IN, h1: int = 64, h2: int = 64) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.fc3(h)

    def export_flat_weights(self) -> np.ndarray:
        """Pack weights into exact C layout: [w1.T, b1, w2, b2, w3, b3] float32."""
        parts = [
            self.fc1.weight.detach().cpu().float().t().contiguous().view(-1).numpy(),
            self.fc1.bias.detach().cpu().float().contiguous().view(-1).numpy(),
            self.fc2.weight.detach().cpu().float().contiguous().view(-1).numpy(),
            self.fc2.bias.detach().cpu().float().contiguous().view(-1).numpy(),
            self.fc3.weight.detach().cpu().float().contiguous().view(-1).numpy(),
            self.fc3.bias.detach().cpu().float().contiguous().view(-1).numpy(),
        ]
        flat = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
        expected = c_nnue_total_floats()
        assert flat.size == expected, f"NNUE weight mismatch: {flat.size} != {expected}"
        return flat

    def save_weights(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "flat_weights": self.export_flat_weights(),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)


class NNUEISMCTSAgent(Agent):
    """Pure-C IS-MCTS powered by ~300ns Sparse NNUE Leaf Eval + 286-Combo C Passing."""

    def __init__(
        self,
        flat_weights: np.ndarray,
        *,
        num_iterations: int = 2000,
        exploration: float = 0.7,
        rollout_blend: float = 0.0,
        pass_worlds: int = 24,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> None:
        self.flat_weights = np.ascontiguousarray(flat_weights, dtype=np.float32)
        self.num_iterations = num_iterations
        self.exploration = exploration
        self.rollout_blend = rollout_blend
        self.pass_worlds = pass_worlds
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self._cached_pass_plan: list[int] = []

        if name is not None:
            self.name = name
        else:
            tags = [f"N={num_iterations}"]
            if rollout_blend > 0:
                tags.append(f"rb={rollout_blend:g}")
            if endgame_trick < 13:
                tags.append(f"Maxn@{endgame_trick}")
            self.name = f"NNUE-ISMCTS({','.join(tags)})"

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
            if not obs.pending_pass:
                self._cached_pass_plan = c_nnue_pass_plan(
                    obs,
                    self.flat_weights,
                    num_worlds=self.pass_worlds,
                    seed=rng.randrange(1 << 62),
                )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            self._cached_pass_plan = c_nnue_pass_plan(
                obs,
                self.flat_weights,
                num_worlds=self.pass_worlds,
                seed=rng.randrange(1 << 62),
            )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            return legal[0]

        return c_ismcts_nnue_act(
            obs,
            self.flat_weights,
            self.num_iterations,
            self.exploration,
            self.rollout_blend,
            self.endgame_trick,
            self.endgame_worlds,
            rng.randrange(1 << 62),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        num_iterations: int = 2000,
        exploration: float = 0.7,
        rollout_blend: float = 0.0,
        pass_worlds: int = 24,
        endgame_trick: int = 13,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> NNUEISMCTSAgent:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        flat = np.ascontiguousarray(ckpt["flat_weights"], dtype=np.float32)
        return cls(
            flat,
            num_iterations=num_iterations,
            exploration=exploration,
            rollout_blend=rollout_blend,
            pass_worlds=pass_worlds,
            endgame_trick=endgame_trick,
            endgame_worlds=endgame_worlds,
            name=name,
        )



def _pack_3layer(net: nn.Module, expected_floats: int) -> np.ndarray:
    parts = [
        net.fc1.weight.detach().cpu().float().t().contiguous().view(-1).numpy(),  # type: ignore[union-attr]
        net.fc1.bias.detach().cpu().float().contiguous().view(-1).numpy(),        # type: ignore[union-attr]
        net.fc2.weight.detach().cpu().float().contiguous().view(-1).numpy(),      # type: ignore[union-attr]
        net.fc2.bias.detach().cpu().float().contiguous().view(-1).numpy(),        # type: ignore[union-attr]
        net.fc3.weight.detach().cpu().float().contiguous().view(-1).numpy(),      # type: ignore[union-attr]
        net.fc3.bias.detach().cpu().float().contiguous().view(-1).numpy(),        # type: ignore[union-attr]
    ]
    flat = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
    assert flat.size == expected_floats, f"Weight size mismatch: {flat.size} != {expected_floats}"
    return flat


class NNUEPVValueNet(nn.Module):
    """Wider 128x64 Omniscient Value Net (376 -> 128 ReLU -> 64 ReLU -> 4) for Pure-C AlphaZero."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(NNUE_IN, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def export_flat_weights(self) -> np.ndarray:
        return _pack_3layer(self, c_pv_v_floats())


class NNUEPVPolicyNet(nn.Module):
    """128x64 Imperfect-Info Policy Net (289 -> 128 ReLU -> 64 ReLU -> 52) for PUCT Priors & Solo Play."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(NUM_PASS_STATE_FEATURES, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, NUM_CARDS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def export_flat_weights(self) -> np.ndarray:
        return _pack_3layer(self, c_pv_p_floats())


def save_nnue_pv_checkpoint(
    path: str | Path,
    v_net: NNUEPVValueNet,
    p_net: NNUEPVPolicyNet | None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": "nnue_pv_128x64",
        "v_flat": v_net.export_flat_weights(),
        "v_state_dict": {k: v.detach().cpu() for k, v in v_net.state_dict().items()},
        "p_flat": None if p_net is None else p_net.export_flat_weights(),
        "p_state_dict": None if p_net is None else {k: v.detach().cpu() for k, v in p_net.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


class NNUEPVAgent(Agent):
    """Level 6: Pure-C Mini-AlphaZero (PUCT + Sparse Policy Prior + Sparse Value + Rollout Blend + Maxn@9).

    Set ``num_iterations = 0`` to evaluate the standalone 0-search Policy Net + 286-pass!
    """

    def __init__(
        self,
        v_flat: np.ndarray,
        p_flat: np.ndarray | None,
        *,
        num_iterations: int = 2000,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        rollout_blend: float = 0.30,
        pass_worlds: int = 24,
        endgame_trick: int = 9,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> None:
        self.v_flat = np.ascontiguousarray(v_flat, dtype=np.float32)
        self.p_flat = None if p_flat is None else np.ascontiguousarray(p_flat, dtype=np.float32)
        self.num_iterations = num_iterations
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.rollout_blend = rollout_blend
        self.pass_worlds = pass_worlds
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self._cached_pass_plan: list[int] = []
        self._p_net_solo: NNUEPVPolicyNet | None = None

        if name is not None:
            self.name = name
        elif num_iterations <= 0:
            self.name = "L5-NNUE-PolicySolo"
        else:
            tags = [f"N={num_iterations}", f"cp={c_puct:g}"]
            if rollout_blend > 0:
                tags.append(f"rb={rollout_blend:g}")
            if endgame_trick < 13:
                tags.append(f"Maxn@{endgame_trick}")
            self.name = f"L6-C-AlphaZero({','.join(tags)})"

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
            if not obs.pending_pass:
                self._cached_pass_plan = c_pv_pass_plan(
                    obs, self.v_flat, num_worlds=self.pass_worlds, seed=rng.randrange(1 << 62)
                )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            self._cached_pass_plan = c_pv_pass_plan(
                obs, self.v_flat, num_worlds=self.pass_worlds, seed=rng.randrange(1 << 62)
            )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            return legal[0]

        if self.num_iterations <= 0 and self._p_net_solo is not None:
            x = torch.from_numpy(encode_pass_state(obs)).unsqueeze(0)
            with torch.inference_mode():
                logits = self._p_net_solo(x)[0].numpy()
            best_c = max(legal, key=lambda c: float(logits[c]))
            return int(best_c)

        return c_puct_nnue_act(
            obs,
            self.v_flat,
            self.p_flat,
            self.num_iterations,
            c_puct=self.c_puct,
            fpu_reduction=self.fpu_reduction,
            rollout_blend=self.rollout_blend,
            endgame_trick=self.endgame_trick,
            endgame_worlds=self.endgame_worlds,
            seed=rng.randrange(1 << 62),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        num_iterations: int = 2000,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        rollout_blend: float = 0.30,
        pass_worlds: int = 24,
        endgame_trick: int = 9,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> NNUEPVAgent:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        bot = cls(
            ckpt["v_flat"],
            ckpt["p_flat"],
            num_iterations=num_iterations,
            c_puct=c_puct,
            fpu_reduction=fpu_reduction,
            rollout_blend=rollout_blend,
            pass_worlds=pass_worlds,
            endgame_trick=endgame_trick,
            endgame_worlds=endgame_worlds,
            name=name,
        )

        if num_iterations <= 0 and ckpt.get("p_state_dict") is not None:
            p_net = NNUEPVPolicyNet().eval()
            p_net.load_state_dict(ckpt["p_state_dict"])
            bot._p_net_solo = p_net
        return bot


class NNUEPV2ValueNet(nn.Module):
    """L6 v2a Value + Tail Net (376 -> 256 ReLU -> 64 ReLU -> 8: 4 scores + 4 tail logits)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(NNUE_IN, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, PV2_V_OUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def export_flat_weights(self) -> np.ndarray:
        return _pack_3layer(self, c_pv2_v_floats())


class NNUEPV2PolicyNet(nn.Module):
    """L6 v2a Imperfect-Info Policy Net w/ played_by[4] memory (497 -> 256 -> 64 -> 52)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(PV2_P_IN, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, NUM_CARDS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def export_flat_weights(self) -> np.ndarray:
        return _pack_3layer(self, c_pv2_p_floats())


class NNUEPV2PassNet(nn.Module):
    """L6 v2a General Pass-Policy Net (56 -> 128 -> 64 -> 52) for realistic simulated opponents."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(PV2_PASS_IN, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, NUM_CARDS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    def export_flat_weights(self) -> np.ndarray:
        return _pack_3layer(self, c_pv2_pass_floats())


class NNUEPV2BeliefNet(nn.Module):
    """L6 v2b Pure-C Sparse Belief Net (497 -> 256 -> 64 -> 156: 52 cards x 3 rel opps)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(PV2_P_IN, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, NUM_CARDS * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x))))).view(-1, NUM_CARDS, 3)

    def export_flat_weights(self) -> np.ndarray:
        return _pack_3layer(self, c_pv2_b_floats())


def save_nnue_pv2_checkpoint(
    path: str | Path,
    v_net: NNUEPV2ValueNet,
    p_net: NNUEPV2PolicyNet | None,
    pass_net: NNUEPV2PassNet | None,
    b_net: NNUEPV2BeliefNet | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": "l6_v2_256x64",
        "v_flat": v_net.export_flat_weights(),
        "v_state_dict": {k: v.detach().cpu() for k, v in v_net.state_dict().items()},
        "p_flat": None if p_net is None else p_net.export_flat_weights(),
        "p_state_dict": None if p_net is None else {k: v.detach().cpu() for k, v in p_net.state_dict().items()},
        "pass_flat": None if pass_net is None else pass_net.export_flat_weights(),
        "pass_state_dict": None
        if pass_net is None
        else {k: v.detach().cpu() for k, v in pass_net.state_dict().items()},
        "b_flat": None if b_net is None else b_net.export_flat_weights(),
        "b_state_dict": None
        if b_net is None
        else {k: v.detach().cpu() for k, v in b_net.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


class NNUEPV2Agent(Agent):
    """Level 6 v2: Pure-C Scaled AlphaZero (256x64 V+Tail + 497-in P + optional Pure-C Belief Net B)."""

    def __init__(
        self,
        v_flat: np.ndarray,
        p_flat: np.ndarray | None,
        pass_flat: np.ndarray | None = None,
        *,
        b_flat: np.ndarray | None = None,
        belief_tau: float = 1.5,
        num_iterations: int = 1200,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        rollout_blend: float = 0.0,
        pass_worlds: int = 24,
        opp_pass_temp: float = 0.35,
        use_pass_net: bool = True,
        endgame_trick: int = 9,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> None:
        self.v_flat = np.ascontiguousarray(v_flat, dtype=np.float32)
        self.p_flat = None if p_flat is None else np.ascontiguousarray(p_flat, dtype=np.float32)
        self.pass_flat = (
            None
            if (pass_flat is None or not use_pass_net)
            else np.ascontiguousarray(pass_flat, dtype=np.float32)
        )
        self.b_flat = None if b_flat is None else np.ascontiguousarray(b_flat, dtype=np.float32)
        self.belief_tau = belief_tau
        self.num_iterations = num_iterations
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.rollout_blend = rollout_blend
        self.pass_worlds = pass_worlds
        self.opp_pass_temp = opp_pass_temp
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self._cached_pass_plan: list[int] = []

        if name is not None:
            self.name = name
        elif num_iterations <= 0:
            self.name = "L5-v2a-PolicySolo"
        else:
            tags = [f"N={num_iterations}"]
            if self.b_flat is not None:
                tags.append(f"B(t={belief_tau:g})")
            if rollout_blend > 0:
                tags.append(f"rb={rollout_blend:g}")
            if endgame_trick < 13:
                tags.append(f"Maxn@{endgame_trick}")
            self.name = f"L6-v2({','.join(tags)})"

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
            if not obs.pending_pass:
                self._cached_pass_plan = c_pv2_pass_plan(
                    obs,
                    self.v_flat,
                    self.pass_flat,
                    num_worlds=self.pass_worlds,
                    opp_pass_temp=self.opp_pass_temp,
                    seed=rng.randrange(1 << 62),
                )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            self._cached_pass_plan = c_pv2_pass_plan(
                obs,
                self.v_flat,
                self.pass_flat,
                num_worlds=self.pass_worlds,
                opp_pass_temp=self.opp_pass_temp,
                seed=rng.randrange(1 << 62),
            )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            return legal[0]

        if self.num_iterations <= 0 and self.p_flat is not None:
            mv = c_pv2_policy_act(obs, self.p_flat)
            return mv if mv in legal else legal[0]

        if self.b_flat is not None:
            return c_puct_pv2_belief_act(
                obs,
                self.v_flat,
                self.p_flat,
                self.b_flat,
                self.num_iterations,
                belief_tau=self.belief_tau,
                c_puct=self.c_puct,
                fpu_reduction=self.fpu_reduction,
                rollout_blend=self.rollout_blend,
                endgame_trick=self.endgame_trick,
                endgame_worlds=self.endgame_worlds,
                seed=rng.randrange(1 << 62),
            )

        return c_puct_pv2_act(
            obs,
            self.v_flat,
            self.p_flat,
            self.num_iterations,
            c_puct=self.c_puct,
            fpu_reduction=self.fpu_reduction,
            rollout_blend=self.rollout_blend,
            endgame_trick=self.endgame_trick,
            endgame_worlds=self.endgame_worlds,
            seed=rng.randrange(1 << 62),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        belief_path: str | Path | None = None,
        belief_tau: float = 1.5,
        use_belief: bool = True,
        num_iterations: int = 1200,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        rollout_blend: float = 0.0,
        pass_worlds: int = 24,
        opp_pass_temp: float = 0.35,
        use_pass_net: bool = True,
        endgame_trick: int = 9,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> NNUEPV2Agent:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        b_flat = ckpt.get("b_flat") if use_belief else None
        if use_belief and belief_path is not None:
            b_ckpt = torch.load(belief_path, map_location="cpu", weights_only=False)
            b_flat = b_ckpt["b_flat"]
        return cls(
            ckpt["v_flat"],
            ckpt["p_flat"],
            ckpt.get("pass_flat"),
            b_flat=b_flat,
            belief_tau=belief_tau,
            num_iterations=num_iterations,
            c_puct=c_puct,
            fpu_reduction=fpu_reduction,
            rollout_blend=rollout_blend,
            pass_worlds=pass_worlds,
            opp_pass_temp=opp_pass_temp,
            use_pass_net=use_pass_net,
            endgame_trick=endgame_trick,
            endgame_worlds=endgame_worlds,
            name=name,
        )


# =============================================================================
# Level 6 v3: Stockfish-Style Quantized INT16/INT8 SCReLU + Tactical Features
# =============================================================================

_PV3_QA = 255.0
_PV3_W1_MAX = 506.0 / 255.0   # 1.9843137... -> int16 in [-506, 506]
_PV3_B1_MAX = 1020.0 / 255.0  # 4.0          -> int16 in [-1020, 1020]
_PV3_QW2 = 64.0
_PV3_W2_MAX = 127.0 / 64.0    # 1.984375     -> int8 in [-127, 127]
_PV3_S2 = 127.0 * 64.0        # 8128.0


def _ste_quant(x: torch.Tensor, scale: float, qmin: int, qmax: int) -> torch.Tensor:
    q = torch.clamp(torch.round(x * scale), qmin, qmax) / scale
    return x + (q - x).detach()


def _pack_pv3_quantized(net: nn.Module, expected_bytes: int) -> np.ndarray:
    with torch.no_grad():
        w1_t = net.fc1.weight.detach().cpu().numpy().astype(np.float32).T  # (IN, 512)
        b1 = net.fc1.bias.detach().cpu().numpy().astype(np.float32)        # (512,)
        w2 = net.fc2.weight.detach().cpu().numpy().astype(np.float32)      # (H2, 512)
        b2 = net.fc2.bias.detach().cpu().numpy().astype(np.float32)        # (H2,)
        w3 = net.fc3.weight.detach().cpu().numpy().astype("<f4")           # (H3, H2)
        b3 = net.fc3.bias.detach().cpu().numpy().astype("<f4")             # (H3,)
        w4 = net.fc4.weight.detach().cpu().numpy().astype("<f4")           # (OUT, H3)
        b4 = net.fc4.bias.detach().cpu().numpy().astype("<f4")             # (OUT,)

        w1_q = np.rint(np.clip(w1_t, -_PV3_W1_MAX, _PV3_W1_MAX) * _PV3_QA).astype("<i2")
        b1_q = np.rint(np.clip(b1, -_PV3_B1_MAX, _PV3_B1_MAX) * _PV3_QA).astype("<i2")
        w2_q = np.rint(np.clip(w2, -_PV3_W2_MAX, _PV3_W2_MAX) * _PV3_QW2).astype(np.int8)
        b2_q = np.rint(b2 * _PV3_S2).astype("<i4")

        raw = b"".join(
            arr.tobytes(order="C")
            for arr in (w1_q, b1_q, w2_q, b2_q, w3, b3, w4, b4)
        )
    buf = np.frombuffer(raw, dtype=np.uint8).copy()
    if buf.size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} quantized bytes, got {buf.size}")
    return buf


class NNUEPV3ValueNet(nn.Module):
    """L6 v3 Omniscient Value Net (484 -> 512 SCReLU -> 32 SCReLU -> 32 SCReLU+skip -> 8)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(PV3_V_IN, 512)
        self.fc2 = nn.Linear(512, 32)
        self.fc3 = nn.Linear(32, 32)
        self.fc4 = nn.Linear(32, PV3_V_OUT)

    def clamp_weights_(self) -> None:
        with torch.no_grad():
            self.fc1.weight.clamp_(-_PV3_W1_MAX, _PV3_W1_MAX)
            self.fc1.bias.clamp_(-_PV3_B1_MAX, _PV3_B1_MAX)
            self.fc2.weight.clamp_(-_PV3_W2_MAX, _PV3_W2_MAX)

    def trunk(self, x: torch.Tensor, *, qat: bool = True) -> torch.Tensor:
        if qat:
            w1 = _ste_quant(self.fc1.weight, _PV3_QA, -506, 506)
            b1 = _ste_quant(self.fc1.bias, _PV3_QA, -1020, 1020)
            h1 = torch.clamp(F.linear(x, w1, b1), 0.0, 1.0).square()
            h1 = _ste_quant(h1, 127.0, 0, 127)
            w2 = _ste_quant(self.fc2.weight, _PV3_QW2, -127, 127)
            b2 = _ste_quant(self.fc2.bias, _PV3_S2, -(1 << 30), 1 << 30)
            h2 = torch.clamp(F.linear(h1, w2, b2), 0.0, 1.0).square()
        else:
            h1 = torch.clamp(self.fc1(x), 0.0, 1.0).square()
            h2 = torch.clamp(self.fc2(h1), 0.0, 1.0).square()
        h3 = torch.clamp(self.fc3(h2), 0.0, 1.0).square() + h2
        return h3

    def forward(self, x: torch.Tensor, *, qat: bool = True) -> torch.Tensor:
        return self.fc4(self.trunk(x, qat=qat))

    @torch.no_grad()
    def forward_int_exact(self, x: torch.Tensor) -> torch.Tensor:
        """Bit-exact PyTorch mirror of C pv3_eval_value integer/fp32 arithmetic."""
        w1_q = torch.round(self.fc1.weight.clamp(-_PV3_W1_MAX, _PV3_W1_MAX) * _PV3_QA).to(torch.int32)
        b1_q = torch.round(self.fc1.bias.clamp(-_PV3_B1_MAX, _PV3_B1_MAX) * _PV3_QA).to(torch.int32)
        k = torch.round(x * 256.0).clamp(0, 256).to(torch.int32)  # (N, IN)
        # Sparse binary features have k==0 or k==256; dense features use >> 8 (floor div by 256)
        acc = b1_q.unsqueeze(0).expand(x.shape[0], -1).clone()
        nz_cols = (k != 0).any(dim=0).nonzero(as_tuple=False).squeeze(-1)
        for col in nz_cols.tolist():
            kc = k[:, col : col + 1]  # (N, 1)
            row = w1_q[:, col].unsqueeze(0)  # (1, 512)
            contrib = torch.where(kc >= 256, row, torch.div(kc * row, 256, rounding_mode="floor"))
            contrib = torch.where(kc <= 0, torch.zeros_like(contrib), contrib)
            acc = acc + contrib
        v = acc.clamp(0, 255)
        h1_q = torch.div(v * v, 512, rounding_mode="floor").to(torch.int32)
        w2_q = torch.round(self.fc2.weight.clamp(-_PV3_W2_MAX, _PV3_W2_MAX) * _PV3_QW2).to(torch.int32)
        b2_q = torch.round(self.fc2.bias * _PV3_S2).to(torch.int32)
        dot = (h1_q @ w2_q.T) + b2_q.unsqueeze(0)
        h2 = torch.clamp(dot.float() * (1.0 / 8128.0), 0.0, 1.0).square()
        h3 = torch.clamp(self.fc3(h2), 0.0, 1.0).square() + h2
        return self.fc4(h3)

    def export_quantized_bytes(self) -> np.ndarray:
        return _pack_pv3_quantized(self, c_pv3_v_bytes())


class NNUEPV3PolicyNet(nn.Module):
    """L6 v3 Info-Set Policy Net (644 -> 512 SCReLU -> 64 SCReLU -> 32 SCReLU -> 52)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(PV3_P_IN, 512)
        self.fc2 = nn.Linear(512, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, NUM_CARDS)

    def clamp_weights_(self) -> None:
        with torch.no_grad():
            self.fc1.weight.clamp_(-_PV3_W1_MAX, _PV3_W1_MAX)
            self.fc1.bias.clamp_(-_PV3_B1_MAX, _PV3_B1_MAX)
            self.fc2.weight.clamp_(-_PV3_W2_MAX, _PV3_W2_MAX)

    def trunk(self, x: torch.Tensor, *, qat: bool = True) -> torch.Tensor:
        if qat:
            w1 = _ste_quant(self.fc1.weight, _PV3_QA, -506, 506)
            b1 = _ste_quant(self.fc1.bias, _PV3_QA, -1020, 1020)
            h1 = torch.clamp(F.linear(x, w1, b1), 0.0, 1.0).square()
            h1 = _ste_quant(h1, 127.0, 0, 127)
            w2 = _ste_quant(self.fc2.weight, _PV3_QW2, -127, 127)
            b2 = _ste_quant(self.fc2.bias, _PV3_S2, -(1 << 30), 1 << 30)
            h2 = torch.clamp(F.linear(h1, w2, b2), 0.0, 1.0).square()
        else:
            h1 = torch.clamp(self.fc1(x), 0.0, 1.0).square()
            h2 = torch.clamp(self.fc2(h1), 0.0, 1.0).square()
        return torch.clamp(self.fc3(h2), 0.0, 1.0).square()

    def forward(self, x: torch.Tensor, *, qat: bool = True) -> torch.Tensor:
        return self.fc4(self.trunk(x, qat=qat))

    @torch.no_grad()
    def forward_int_exact(self, x: torch.Tensor) -> torch.Tensor:
        """Bit-exact PyTorch mirror of C pv3_eval_policy_probs integer/fp32 arithmetic."""
        w1_q = torch.round(self.fc1.weight.clamp(-_PV3_W1_MAX, _PV3_W1_MAX) * _PV3_QA).to(torch.int32)
        b1_q = torch.round(self.fc1.bias.clamp(-_PV3_B1_MAX, _PV3_B1_MAX) * _PV3_QA).to(torch.int32)
        k = torch.round(x * 256.0).clamp(0, 256).to(torch.int32)
        acc = b1_q.unsqueeze(0).expand(x.shape[0], -1).clone()
        nz_cols = (k != 0).any(dim=0).nonzero(as_tuple=False).squeeze(-1)
        for col in nz_cols.tolist():
            kc = k[:, col : col + 1]
            row = w1_q[:, col].unsqueeze(0)
            contrib = torch.where(kc >= 256, row, torch.div(kc * row, 256, rounding_mode="floor"))
            contrib = torch.where(kc <= 0, torch.zeros_like(contrib), contrib)
            acc = acc + contrib
        v = acc.clamp(0, 255)
        h1_q = torch.div(v * v, 512, rounding_mode="floor").to(torch.int32)
        w2_q = torch.round(self.fc2.weight.clamp(-_PV3_W2_MAX, _PV3_W2_MAX) * _PV3_QW2).to(torch.int32)
        b2_q = torch.round(self.fc2.bias * _PV3_S2).to(torch.int32)
        dot = (h1_q @ w2_q.T) + b2_q.unsqueeze(0)
        h2 = torch.clamp(dot.float() * (1.0 / 8128.0), 0.0, 1.0).square()
        h3 = torch.clamp(self.fc3(h2), 0.0, 1.0).square()
        return self.fc4(h3)

    def export_quantized_bytes(self) -> np.ndarray:
        return _pack_pv3_quantized(self, c_pv3_p_bytes())


def save_nnue_pv3_checkpoint(
    path: str | Path,
    v_net: NNUEPV3ValueNet,
    p_net: NNUEPV3PolicyNet | None,
    pass_net: NNUEPV2PassNet | None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": "l6_v3_screlu_q16_8",
        "v_bytes": v_net.export_quantized_bytes(),
        "v_state_dict": {k: v.detach().cpu() for k, v in v_net.state_dict().items()},
        "p_bytes": None if p_net is None else p_net.export_quantized_bytes(),
        "p_state_dict": None if p_net is None else {k: v.detach().cpu() for k, v in p_net.state_dict().items()},
        "pass_flat": None if pass_net is None else pass_net.export_flat_weights(),
        "pass_state_dict": None
        if pass_net is None
        else {k: v.detach().cpu() for k, v in pass_net.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


class NNUEPV3Agent(Agent):
    """Level 6 v3: Stockfish-Style Quantized INT16/INT8 SCReLU + Tactical Features + SO-ISMCTS."""

    def __init__(
        self,
        v_bytes: np.ndarray,
        p_bytes: np.ndarray | None,
        pass_flat: np.ndarray | None = None,
        *,
        num_iterations: int = 1600,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        pass_worlds: int = 32,
        opp_pass_temp: float = 0.35,
        use_pass_net: bool = True,
        endgame_trick: int = 9,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> None:
        self.v_bytes = np.ascontiguousarray(v_bytes, dtype=np.uint8)
        self.p_bytes = None if p_bytes is None else np.ascontiguousarray(p_bytes, dtype=np.uint8)
        self.pass_flat = (
            None
            if (pass_flat is None or not use_pass_net)
            else np.ascontiguousarray(pass_flat, dtype=np.float32)
        )
        self.num_iterations = num_iterations
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.pass_worlds = pass_worlds
        self.opp_pass_temp = opp_pass_temp
        self.endgame_trick = endgame_trick
        self.endgame_worlds = endgame_worlds
        self._cached_pass_plan: list[int] = []

        if name is not None:
            self.name = name
        elif num_iterations <= 0:
            self.name = "L5-v3-PolicySolo"
        else:
            tags = [f"N={num_iterations}"]
            if endgame_trick < 13:
                tags.append(f"Maxn@{endgame_trick}")
            self.name = f"L6-v3({','.join(tags)})"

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
            if not obs.pending_pass:
                self._cached_pass_plan = c_pv3_pass_plan(
                    obs,
                    self.v_bytes,
                    self.pass_flat,
                    num_worlds=self.pass_worlds,
                    opp_pass_temp=self.opp_pass_temp,
                    seed=rng.randrange(1 << 62),
                )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            self._cached_pass_plan = c_pv3_pass_plan(
                obs,
                self.v_bytes,
                self.pass_flat,
                num_worlds=self.pass_worlds,
                opp_pass_temp=self.opp_pass_temp,
                seed=rng.randrange(1 << 62),
            )
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            return legal[0]

        if self.num_iterations <= 0 and self.p_bytes is not None:
            mv = c_pv3_policy_act(obs, self.p_bytes)
            return mv if mv in legal else legal[0]

        return c_puct_pv3_act(
            obs,
            self.v_bytes,
            self.p_bytes,
            self.num_iterations,
            c_puct=self.c_puct,
            fpu_reduction=self.fpu_reduction,
            endgame_trick=self.endgame_trick,
            endgame_worlds=self.endgame_worlds,
            seed=rng.randrange(1 << 62),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        num_iterations: int = 1600,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        pass_worlds: int = 32,
        opp_pass_temp: float = 0.35,
        use_pass_net: bool = True,
        endgame_trick: int = 9,
        endgame_worlds: int = 32,
        name: str | None = None,
    ) -> NNUEPV3Agent:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            ckpt["v_bytes"],
            ckpt["p_bytes"],
            ckpt.get("pass_flat"),
            num_iterations=num_iterations,
            c_puct=c_puct,
            fpu_reduction=fpu_reduction,
            pass_worlds=pass_worlds,
            opp_pass_temp=opp_pass_temp,
            use_pass_net=use_pass_net,
            endgame_trick=endgame_trick,
            endgame_worlds=endgame_worlds,
            name=name,
        )
