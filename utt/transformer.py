"""Phase 2: Exact Suit- & Rank-Power-Invariant Rule-Conditioned Card-Transformer (UTT v2).

Architecture (57 tokens = 52 cards + 4 suits + 1 global/rule token):
  - ZERO learned positional embeddings over cards or suits.
  - Precomputed relational attention-type matrix R[57, 57] with 8 structural relations:
      0: card self
      1: card <-> different card in SAME suit
      2: card <-> card in DIFFERENT suit
      3: card <-> its OWN suit token (and vice versa)
      4: card <-> OTHER suit token (and vice versa)
      5: suit token self
      6: suit token <-> OTHER suit token
      7: any token <-> GLOBAL/RULE token (including global self)
  - Each Transformer layer adds a learned per-head scalar bias `rel_bias[head, R[i, j]]`
    into scaled dot-product attention (FlashAttention / fused SDPA).
  - Mathematically guarantees EXACT invariance/equivariance under ALL 4! x (13!)^4
    suit and per-suit card_power permutations!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hearts_ai.agents.base import Agent
from hearts_ai.engine import Observation
from utt.c_backend import (
    UTT_PC_DIM,
    UTT_PG_DIM,
    UTT_PS_DIM,
    UTT_VC_DIM,
    UTT_VG_DIM,
    UTT_VS_DIM,
    VecUTTPuctBatch,
    c_utt_encode_pass_batch,
    hearts_obs_to_utt_obs,
)
from utt.rules import HEARTS_RULES, TrickRules


@dataclass(frozen=True)
class UTTTransformerConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    ffn_dim: int = 256
    dropout: float = 0.10


def _build_relation_matrix() -> torch.Tensor:
    """Build (57, 57) integer relation matrix R[i, j] in 0..7 invariant to all 4! x (13!)^4 perms."""
    r = torch.zeros((57, 57), dtype=torch.long)
    for i in range(57):
        for j in range(57):
            if i == 56 or j == 56:
                r[i, j] = 7
            elif i < 52 and j < 52:
                if i == j:
                    r[i, j] = 0
                elif (i // 13) == (j // 13):
                    r[i, j] = 1
                else:
                    r[i, j] = 2
            elif i < 52 and 52 <= j < 56:
                r[i, j] = 3 if (i // 13) == (j - 52) else 4
            elif 52 <= i < 56 and j < 52:
                r[i, j] = 3 if (i - 52) == (j // 13) else 4
            else:
                # Both are suit tokens 52..55
                r[i, j] = 5 if i == j else 6
    return r


class _RelBiasTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 8))

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, rel_idx: torch.Tensor) -> torch.Tensor:
        # x: (B, 57, D), rel_idx: (57, 57) long
        bsz, seq, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, 57, H, Dh)
        q = q.transpose(1, 2)  # (B, H, 57, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # (H, 57, 57) -> (1, H, 57, 57) float bias matching q.dtype
        bias = self.rel_bias[:, rel_idx].unsqueeze(0).to(dtype=q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq, d)
        x = x + self.drop(self.proj(out))

        h2 = self.norm2(x)
        x = x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(h2)))))
        return x


class UTTCardTransformerBackbone(nn.Module):
    """Shared 57-token exact-invariant Card-Transformer backbone."""

    def __init__(
        self,
        card_dim: int,
        suit_dim: int,
        glob_dim: int,
        cfg: UTTTransformerConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Each card token sees its own card features + its suit summary features
        self.card_in = nn.Sequential(
            nn.Linear(card_dim + suit_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.suit_in = nn.Sequential(
            nn.Linear(suit_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.glob_in = nn.Sequential(
            nn.Linear(glob_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Shared type embeddings (1 per token kind, NEVER per suit/card index!)
        self.type_card = nn.Parameter(torch.zeros(1, 1, d))
        self.type_suit = nn.Parameter(torch.zeros(1, 1, d))
        self.type_glob = nn.Parameter(torch.zeros(1, 1, d))

        self.blocks = nn.ModuleList(
            [_RelBiasTransformerBlock(d, cfg.n_heads, cfg.ffn_dim, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d)
        self.register_buffer("rel_idx", _build_relation_matrix(), persistent=False)

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor) -> torch.Tensor:
        # xc: (B, 52, Dc), xs: (B, 4, Ds), xg: (B, Dg) -> tokens (B, 57, D)
        bsz = xc.shape[0]
        # Broadcast each suit's features to its 13 cards
        xs_cards = xs.unsqueeze(2).expand(bsz, 4, 13, xs.shape[-1]).reshape(bsz, 52, xs.shape[-1])
        c_tok = self.card_in(torch.cat([xc, xs_cards], dim=-1)) + self.type_card
        s_tok = self.suit_in(xs) + self.type_suit
        g_tok = self.glob_in(xg).unsqueeze(1) + self.type_glob

        x = torch.cat([c_tok, s_tok, g_tok], dim=1)  # (B, 57, D)
        for blk in self.blocks:
            x = blk(x, self.rel_idx)
        return self.final_norm(x)


class UTTTransformerV(nn.Module):
    """Omniscient determinized Value Card-Transformer -> (val_rel[4], moon_logits[4], tricks_pred[4])."""

    def __init__(self, cfg: UTTTransformerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or UTTTransformerConfig()
        d = self.cfg.d_model
        self.backbone = UTTCardTransformerBackbone(UTT_VC_DIM, UTT_VS_DIM, UTT_VG_DIM, self.cfg)
        self.head_mlp = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
        )
        self.val_head = nn.Linear(d, 4)
        self.moon_head = nn.Linear(d, 4)
        self.tricks_head = nn.Linear(d, 4)

    def forward(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        toks = self.backbone(xc, xs, xg)  # (B, 57, D)
        c_tok = toks[:, :52, :]
        s_tok = toks[:, 52:56, :]
        g_tok = toks[:, 56, :]

        # Mask card pool by active card flag xc[..., 19] so played cards don't dilute pooling
        active = xc[..., 19:20]
        c_mean = (c_tok * active).sum(dim=1) / active.sum(dim=1).clamp_min(1.0)
        s_mean = s_tok.mean(dim=1)
        s_max = s_tok.max(dim=1).values

        h = self.head_mlp(torch.cat([g_tok, s_mean, s_max, c_mean], dim=-1))
        val = self.val_head(h)
        moon_logits = self.moon_head(h)
        tricks_pred = self.tricks_head(h)
        return val, moon_logits, tricks_pred


class UTTTransformerP(nn.Module):
    """Info-set Policy Card-Transformer -> card logits (B, 52)."""

    def __init__(self, cfg: UTTTransformerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or UTTTransformerConfig()
        d = self.cfg.d_model
        self.backbone = UTTCardTransformerBackbone(UTT_PC_DIM, UTT_PS_DIM, UTT_PG_DIM, self.cfg)
        self.act_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 1),
        )

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor) -> torch.Tensor:
        bsz = xc.shape[0]
        toks = self.backbone(xc, xs, xg)  # (B, 57, D)
        c_tok = toks[:, :52, :]
        s_tok = toks[:, 52:56, :]
        g_tok = toks[:, 56, :]

        s_exp = s_tok.unsqueeze(2).expand(bsz, 4, 13, -1).reshape(bsz, 52, -1)
        g_exp = g_tok.unsqueeze(1).expand(bsz, 52, -1)
        return self.act_head(torch.cat([c_tok, s_exp, g_exp], dim=-1)).squeeze(-1)


def count_parameters(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def save_utt_transformer_ckpt(
    path: str | Path,
    v_net: UTTTransformerV,
    p_net: UTTTransformerP,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Handle torch.compile wrapped models cleanly
    vm = v_net._orig_mod if hasattr(v_net, "_orig_mod") else v_net
    pm = p_net._orig_mod if hasattr(p_net, "_orig_mod") else p_net
    payload: dict[str, Any] = {
        "arch": "utt_transformer_v2",
        "cfg": asdict(vm.cfg),
        "v_state_dict": {k: v.detach().cpu() for k, v in vm.state_dict().items()},
        "p_state_dict": {k: v.detach().cpu() for k, v in pm.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_utt_transformer_ckpt(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[UTTTransformerV, UTTTransformerP, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = UTTTransformerConfig(**ckpt["cfg"])
    v_net = UTTTransformerV(cfg)
    p_net = UTTTransformerP(cfg)
    v_net.load_state_dict(ckpt["v_state_dict"])
    p_net.load_state_dict(ckpt["p_state_dict"])
    v_net.to(device).eval()
    p_net.to(device).eval()
    return v_net, p_net, ckpt


def make_gpu_eval_fns(
    v_net: UTTTransformerV,
    p_net: UTTTransformerP,
    device: torch.device,
    use_amp: bool = True,
):
    """Build fast batched numpy->torch->numpy V and P evaluators for VecUTTPuctBatch / VecUTTSelfPlayPool."""
    dev_type = device.type
    if dev_type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif dev_type == "mps":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.bfloat16
        use_amp = False

    def eval_v(vc: np.ndarray, vs: np.ndarray, vg: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            t_vc = torch.from_numpy(vc).to(device, non_blocking=True)
            t_vs = torch.from_numpy(vs).to(device, non_blocking=True)
            t_vg = torch.from_numpy(vg).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    val, _, _ = v_net(t_vc, t_vs, t_vg)
            else:
                val, _, _ = v_net(t_vc, t_vs, t_vg)
            return val.float().clamp(-1.0, 1.0).cpu().numpy()

    def eval_p(pc: np.ndarray, ps: np.ndarray, pg: np.ndarray, pm: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            t_pc = torch.from_numpy(pc).to(device, non_blocking=True)
            t_ps = torch.from_numpy(ps).to(device, non_blocking=True)
            t_pg = torch.from_numpy(pg).to(device, non_blocking=True)
            t_pm = torch.from_numpy(pm > 0).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    logits = p_net(t_pc, t_ps, t_pg)
            else:
                logits = p_net(t_pc, t_ps, t_pg)
            logits = logits.float().masked_fill(~t_pm, -1e9)
            probs = torch.softmax(logits, dim=-1)
            return probs.cpu().numpy()

    return eval_v, eval_p


class UTTTransformerHeartsAgent(Agent):
    """Wraps a Phase 2 UTT Card-Transformer to play Standard Hearts strictly zero-shot."""

    def __init__(
        self,
        v_net: UTTTransformerV,
        p_net: UTTTransformerP,
        *,
        device: str | torch.device = "cpu",
        rules: TrickRules = HEARTS_RULES,
        num_iterations: int = 400,
        c_puct: float = 1.25,
        fpu_reduction: float = 0.08,
        pass_worlds: int = 16,
        endgame_trick: int = 9,
        endgame_worlds: int = 24,
        name: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.v_net = v_net.to(self.device).eval()
        self.p_net = p_net.to(self.device).eval()
        self.eval_v, self.eval_p = make_gpu_eval_fns(self.v_net, self.p_net, self.device)
        self.rules = rules
        self.num_iterations = int(num_iterations)
        self.c_puct = float(c_puct)
        self.fpu_reduction = float(fpu_reduction)
        self.pass_worlds = int(pass_worlds)
        self.endgame_trick = int(endgame_trick)
        self.endgame_worlds = int(endgame_worlds)
        self._batch = VecUTTPuctBatch(1, max_iters=max(1, self.num_iterations))
        self._cached_pass_plan: list[int] = []
        self.name = name or (
            "UTT-v2-Transformer(Solo)" if num_iterations <= 0 else f"UTT-v2-Transformer(N={num_iterations})"
        )

    def _plan_pass(self, u_obs, seed: int) -> list[int]:
        vc, vs, vg, combos, nc = c_utt_encode_pass_batch(u_obs, num_worlds=self.pass_worlds, seed=seed)
        if nc <= 0:
            return []
        # Evaluate all (num_worlds * nc) candidates in batched GPU chunks of 512
        vals = np.empty(len(vc), dtype=np.float32)
        for s in range(0, len(vc), 512):
            e = min(len(vc), s + 512)
            vals[s:e] = self.eval_v(vc[s:e], vs[s:e], vg[s:e])[:, 0]
        totals = vals.reshape(self.pass_worlds, nc).mean(axis=0)
        best_ci = int(np.argmax(totals))
        k_pass = int(u_obs.rules.pass_count)
        return [int(combos[best_ci, k]) for k in range(k_pass)]

    def act(self, obs: Observation, legal_mask: list[bool], rng: random.Random) -> int:
        legal = [c for c, ok in enumerate(legal_mask) if ok]
        if len(legal) == 1:
            return legal[0]

        u_obs = hearts_obs_to_utt_obs(obs, self.rules)
        if obs.phase == "pass":
            if not obs.pending_pass:
                self._cached_pass_plan = self._plan_pass(u_obs, seed=rng.randrange(1 << 62))
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            self._cached_pass_plan = self._plan_pass(u_obs, seed=rng.randrange(1 << 62))
            for c in self._cached_pass_plan:
                if c in legal:
                    return c
            return legal[0]

        moves, _ = self._batch.search(
            [u_obs],
            self.eval_v,
            self.eval_p,
            iters=self.num_iterations,
            c_puct=self.c_puct,
            fpu_reduction=self.fpu_reduction,
            dirichlet_eps=0.0,
            endgame_trick=self.endgame_trick,
            endgame_worlds=self.endgame_worlds,
            seed=rng.randrange(1 << 62),
        )
        mv = int(moves[0])
        return mv if mv in legal else legal[0]

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> UTTTransformerHeartsAgent:
        device = kwargs.pop("device", "cpu")
        v_net, p_net, _ = load_utt_transformer_ckpt(path, device=device)
        return cls(v_net, p_net, device=device, **kwargs)
