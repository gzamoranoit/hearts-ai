"""UTT v6 Architecture Bake-Off Contenders (All 51-Bin Unbiased HL-Gauss + Exact Suit/Rank-Power Equivariance).

Four genuinely distinct V architectures sharing the exact same forward / forward_value_only API:
  1. Baseline_3M_TF  : UTT v4-size Transformer (d=192, L=6, h=6, ffn=512, ~3.3M) + 51-bin + Same-Trick edge
  2. Scaled_14M_TF   : Scaled-up Transformer   (d=384, L=8, h=8, ffn=1024, ~14.5M) + 51-bin + Same-Trick edge
  3. HyperNNUE       : Non-Transformer #1 — Rule Hypernetwork generates game-specific Low-Rank + FiLM weights
                       for a fast suit/player-equivariant NNUE (~10M hypernet -> tiny fast specialist!)
  4. DeepSets_FiLM   : Non-Transformer #2 — Attention-free Equivariant DeepSets-FiLM with exact max/min/mean
                       suit, holder-hand, and clause pooling (~8.5M, zero 61x61 attention matrices!)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utt_v4.c_backend import (
    UTT4_CL_DIM,
    UTT4_MAX_CLAUSES,
    UTT4_VC_DIM,
    UTT4_VG_DIM,
    UTT4_VS_DIM,
)
from utt_v4.transformer import SwiGLU, UTT4BackboneConfig
from utt_v5.model import HL51_EDGE_BOUND, HL51_NUM_BINS, HL51_SIGMA
from utt_v6.model import NUM_RELATIONS_V6, NUM_TOKENS_V6, _RelAttnBlockV6


class _VHeadsMixin(nn.Module):
    """Shared 51-bin unbiased HL-Gauss V + Trick + Clause + Moon auxiliary heads."""

    def _init_v_heads(
        self,
        in_dim: int,
        hidden_dim: int,
        dropout: float = 0.08,
        n_bins: int = HL51_NUM_BINS,
        edge_bound: float = HL51_EDGE_BOUND,
        hl_sigma: float = HL51_SIGMA,
    ) -> None:
        self.n_bins = int(n_bins)
        self.edge_bound = float(edge_bound)
        self.hl_sigma = float(hl_sigma)

        self.val_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4 * self.n_bins),
        )
        self.trick_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4 * 14),
        )
        self.clause_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4 * UTT4_MAX_CLAUSES),
        )
        self.aux_moon = nn.Sequential(
            nn.Linear(in_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        edges = torch.linspace(-self.edge_bound, self.edge_bound, self.n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", centers, persistent=False)

    def _readout_value_only(self, h: torch.Tensor) -> torch.Tensor:
        v_logits = self.val_head(h).view(-1, 4, self.n_bins)
        return (F.softmax(v_logits.float(), dim=-1) * self.bin_centers).sum(dim=-1)

    def _readout_all(
        self, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v_logits = self.val_head(h).view(-1, 4, self.n_bins)
        t_logits = self.trick_head(h).view(-1, 4, 14)
        c_logits = self.clause_head(h).view(-1, 4, UTT4_MAX_CLAUSES)
        moon_l = self.aux_moon(h)
        v_exp = (F.softmax(v_logits.float(), dim=-1) * self.bin_centers).sum(dim=-1)
        return v_exp, v_logits, t_logits, c_logits, moon_l


# ---------------------------------------------------------------------------
# Contenders 1 & 2: 11-Relation Card-Transformer V (3.3M Baseline & 14.5M Scaled)
# ---------------------------------------------------------------------------

class UTT6CardTransformerVBackbone(nn.Module):
    """61-token suit/rank-power equivariant V backbone with 11-relation dynamic attention (incl. Same-Past-Trick)."""

    def __init__(self, cfg: UTT4BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.card_proj = nn.Sequential(nn.Linear(UTT4_VC_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.suit_proj = nn.Sequential(nn.Linear(UTT4_VS_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.clause_proj = nn.Sequential(nn.Linear(UTT4_CL_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.glob_proj = nn.Sequential(nn.Linear(UTT4_VG_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)

        self.blocks = nn.ModuleList([_RelAttnBlockV6(cfg) for _ in range(cfg.n_layers)])
        self.ln_out = nn.LayerNorm(d)

        base = torch.zeros(NUM_TOKENS_V6, NUM_TOKENS_V6, dtype=torch.long)
        for i in range(NUM_TOKENS_V6):
            base[i, i] = 1
        for su in range(4):
            s_tok = 52 + su
            for r in range(13):
                c = su * 13 + r
                base[c, s_tok] = 4
                base[s_tok, c] = 5
            base[s_tok, 60] = 7
            base[60, s_tok] = 7
        for c in range(52):
            base[c, 60] = 6
            base[60, c] = 6
        for k in range(4):
            c_tok = 56 + k
            base[c_tok, 60] = 9
            base[60, c_tok] = 9
        base_oh = F.one_hot(base.view(-1), num_classes=NUM_RELATIONS_V6).float().transpose(0, 1).contiguous()
        self.register_buffer("_base_onehot", base_oh, persistent=False)

        same_suit = torch.zeros(52, 52, dtype=torch.bool)
        for su in range(4):
            same_suit[su * 13 : (su + 1) * 13, su * 13 : (su + 1) * 13] = True
        self.register_buffer("_same_suit", same_suit, persistent=False)
        self.register_buffer("_not_eye52", ~torch.eye(52, dtype=torch.bool), persistent=False)

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> torch.Tensor:
        B = xc.shape[0]
        c_e = self.card_proj(xc) + self.type_emb[0]
        s_e = self.suit_proj(xs) + self.type_emb[1]
        cl_e = self.clause_proj(xcl) + self.type_emb[2]
        g_e = self.glob_proj(xg).unsqueeze(1) + self.type_emb[3]
        x = torch.cat([c_e, s_e, cl_e, g_e], dim=1)

        pw = xc[:, :, 0]
        diff = pw.unsqueeze(2) - pw.unsqueeze(1)
        ss = self._same_suit.unsqueeze(0)

        dyn = xc.new_zeros((B, 4, NUM_TOKENS_V6, NUM_TOKENS_V6))
        dyn[:, 0, :52, :52] = (ss & (diff > 1e-4)).to(xc.dtype)
        dyn[:, 1, :52, :52] = (ss & (diff < -1e-4)).to(xc.dtype)

        # In V encoding: clause membership is xc[:, :, 20:24], trick_idx/H is xc[:, :, 24]!
        cl_mem = xc[:, :, 20:24] > 0.5
        cl_active = xcl[:, :, 0] < 0.5
        link = (cl_mem & cl_active.unsqueeze(1)).to(xc.dtype)
        dyn[:, 2, :52, 56:60] = link
        dyn[:, 2, 56:60, :52] = link.transpose(1, 2)

        tidx = xc[:, :, 24]
        played_mask = tidx > 1e-4
        same_t = (
            played_mask.unsqueeze(2)
            & played_mask.unsqueeze(1)
            & ((tidx.unsqueeze(2) - tidx.unsqueeze(1)).abs() < 1e-4)
            & self._not_eye52.unsqueeze(0)
        )
        dyn[:, 3, :52, :52] = same_t.to(xc.dtype)

        dyn_masks_flat = dyn.view(B, 4, NUM_TOKENS_V6 * NUM_TOKENS_V6)
        key_bias = xc.new_zeros((B, 1, 1, NUM_TOKENS_V6))
        key_bias[:, 0, 0, 56:60] = torch.where(cl_active, 0.0, -1e4)

        for blk in self.blocks:
            x = blk(x, self._base_onehot, dyn_masks_flat, key_bias)
        return self.ln_out(x)


class TransformerVContender(_VHeadsMixin):
    def __init__(self, cfg: UTT4BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = UTT6CardTransformerVBackbone(cfg)
        self._init_v_heads(in_dim=cfg.d_model * 3, hidden_dim=cfg.d_model, dropout=cfg.dropout)

    def _pool(self, toks: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [toks[:, 60, :], toks[:, 52:56, :].mean(dim=1), toks[:, 56:60, :].mean(dim=1)],
            dim=-1,
        )

    def forward_value_only(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> torch.Tensor:
        return self._readout_value_only(self._pool(self.backbone(xc, xs, xg, xcl)))

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor):
        return self._readout_all(self._pool(self.backbone(xc, xs, xg, xcl)))


# ---------------------------------------------------------------------------
# Contender 3 (Non-Transformer #1): Rule Hypernetwork -> Specialist Equivariant NNUE
# ---------------------------------------------------------------------------

# Static rule-only feature slices (invariant across every trick/node of a hand!)
# From utt4_encode_global_and_clauses:
#   xg[20..25]: trick_mass, neg_mass, has_trump, must_trump, must_overtrump, has_broken
#   xg[27..29]: first_trick_no_pen, team_mode, moon_mode
#   xg[40..41]: trick_val_pos, trick_val_neg
#   xg[44..53]: num_players, active_seats(3), hand_size, kitty_frac, pass_cnt, has_contract, has_combo, screw_dealer
#   xg[63]:     partner_pass_helper
_STATIC_G_IDX = (
    20, 21, 22, 23, 24, 25,
    27, 28, 29,
    40, 41,
    44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
    63,
)
_STATIC_CL_DIM = 11  # xcl[:, :, 0:11] = type one-hot (6) + static rule params (5)
_STATIC_S_IDX = (0, 2)  # xs[:, :, 0]=is_trump, xs[:, :, 2]=is_broken_suit


class _LowRankHyperLinear(nn.Module):
    """Linear layer W + (U_r @ V_r^T) where game-specific low-rank delta is synthesized by the Rule Hypernetwork.

    Supports both per-sample rule weights (B, ...) during mixed-game training AND broadcast cached rule weights
    (1, ...) during single-hand MCTS evaluation with zero approximation error!
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int = 16) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.base_w = nn.Parameter(torch.empty(out_dim, in_dim))
        self.base_b = nn.Parameter(torch.zeros(out_dim))
        nn.init.kaiming_uniform_(self.base_w, a=math.sqrt(5))
        self.scale = 1.0 / math.sqrt(float(rank))

    def forward(self, x: torch.Tensor, u: torch.Tensor, v: torch.Tensor, db: torch.Tensor) -> torch.Tensor:
        # x: (B, in_dim) or (B, N, in_dim); u: (B_rw, out_dim, R); v: (B_rw, in_dim, R); db: (B_rw, out_dim)
        out = F.linear(x, self.base_w, self.base_b)
        if x.dim() == 2:
            h_r = torch.matmul(x.unsqueeze(1), v).squeeze(1)
            delta = torch.matmul(h_r.unsqueeze(1), u.transpose(-1, -2)).squeeze(1) * self.scale + db
        else:
            h_r = torch.matmul(x, v)
            delta = torch.matmul(h_r, u.transpose(-1, -2)) * self.scale + db.unsqueeze(1)
        return out + delta


class HyperNNUEContender(_VHeadsMixin):
    """Non-Transformer #1: Rule Hypernetwork generates custom per-game Low-Rank + FiLM weights for a fast Equivariant NNUE.

    Zero self-attention! Preserves exact 4! * (13!)^4 suit- and rank-power-equivariance:
      - Rule Hypernetwork reads ONLY static hand-rule features (invariant across every trick of a hand!)
        and synthesizes game-specific low-rank weights (U, V, db) + FiLM gates ONCE per hand at MCTS time.
      - Fast Specialist NNUE encodes each card (with suit context + routed active clause features) via those
        synthesized game-specific weights, pools by suit (mean/max), seat hand (mean/max across seats 0..3),
        active clauses (mean/max), and current trick, then runs a fast game-adapted FiLM ResMLP!
    """

    def __init__(
        self,
        d_card: int = 192,
        d_rule: int = 384,
        d_board: int = 512,
        rank: int = 16,
        n_res_blocks: int = 4,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_card = d_card
        self.d_rule = d_rule
        self.d_board = d_board
        self.rank = rank
        self.register_buffer("_static_g_idx", torch.tensor(_STATIC_G_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("_static_s_idx", torch.tensor(_STATIC_S_IDX, dtype=torch.long), persistent=False)

        # ---- 1. Static Rule Hypernetwork (runs ONCE per hand at MCTS test time!) ----
        self.rule_cl_enc = nn.Sequential(nn.Linear(_STATIC_CL_DIM, 128), nn.GELU(), nn.Linear(128, 128))
        self.rule_su_enc = nn.Sequential(nn.Linear(len(_STATIC_S_IDX), 64), nn.GELU(), nn.Linear(64, 64))
        rule_in_dim = len(_STATIC_G_IDX) + 128 * 2 + 64 * 2
        self.rule_trunk = nn.Sequential(
            nn.Linear(rule_in_dim, d_rule),
            nn.LayerNorm(d_rule),
            nn.GELU(),
            nn.Linear(d_rule, d_rule),
            nn.LayerNorm(d_rule),
            nn.GELU(),
            nn.Linear(d_rule, d_rule),
            nn.LayerNorm(d_rule),
            nn.GELU(),
        )
        # Synthesize low-rank weights for Card Encoder & Board Trunk
        self.card_in_dim = UTT4_VC_DIM + 64 + 64  # card(29) + suit_ctx(64) + routed_clause_ctx(64)
        self.suit_ctx_proj = nn.Sequential(nn.Linear(UTT4_VS_DIM, 64), nn.GELU(), nn.Linear(64, 64))
        self.dyn_cl_proj = nn.Sequential(nn.Linear(UTT4_CL_DIM, 64), nn.GELU(), nn.Linear(64, 64))

        self.hyper_card_u = nn.Linear(d_rule, d_card * rank)
        self.hyper_card_v = nn.Linear(d_rule, self.card_in_dim * rank)
        self.hyper_card_b = nn.Linear(d_rule, d_card)

        self.hyper_card2_u = nn.Linear(d_rule, d_card * rank)
        self.hyper_card2_v = nn.Linear(d_rule, (d_card * 4) * rank)
        self.hyper_card2_b = nn.Linear(d_rule, d_card)

        self.hyper_board_u = nn.Linear(d_rule, d_board * rank)
        self.hyper_board_v = nn.Linear(d_rule, d_board * rank)
        self.hyper_board_b = nn.Linear(d_rule, d_board)

        self.hyper_film = nn.Linear(d_rule, n_res_blocks * 2 * d_board)
        # Small init on hypernetwork heads so initial generated deltas start near zero (rock-solid stability!)
        for m in (
            self.hyper_card_u, self.hyper_card_v, self.hyper_card_b,
            self.hyper_card2_u, self.hyper_card2_v, self.hyper_card2_b,
            self.hyper_board_u, self.hyper_board_v, self.hyper_board_b,
            self.hyper_film,
        ):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)

        # ---- 2. Blazing-Fast Game-Adapted 2-Hop Equivariant Specialist NNUE ----
        self.card_l1 = _LowRankHyperLinear(self.card_in_dim, d_card, rank=rank)
        self.card_ln1 = nn.LayerNorm(d_card)
        self.card_l2 = _LowRankHyperLinear(d_card * 4, d_card, rank=rank)
        self.card_ln2 = nn.LayerNorm(d_card)

        # Suit-level equivariant summary: [suit_raw(18), suit_cards_mean(d_card), suit_cards_max(d_card)] -> 192
        self.suit_agg = nn.Sequential(
            nn.Linear(UTT4_VS_DIM + d_card * 2, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 192),
        )
        # Seat-hand summary + symmetric suit pool + dynamic clause pool + trick/all-cards pool + global + rule emb
        board_in = (
            4 * (d_card * 2)  # 4 seats x (mean + max of cards held by seat!)
            + 192 * 2         # symmetric suit summary (mean + max across 4 suits)
            + 64 * 2          # dynamic active clause summary (mean + max across active clauses)
            + d_card * 2      # trick-cards pool + global unplayed cards max
            + UTT4_VG_DIM
            + d_rule
        )
        self.board_in_proj = nn.Sequential(
            nn.Linear(board_in, d_board),
            nn.LayerNorm(d_board),
            nn.GELU(),
        )
        self.board_hyper_layer = _LowRankHyperLinear(d_board, d_board, rank=rank)
        self.board_hyper_ln = nn.LayerNorm(d_board)

        self.res_lns = nn.ModuleList([nn.LayerNorm(d_board) for _ in range(n_res_blocks)])
        self.res_ffns = nn.ModuleList([SwiGLU(d_board, d_board * 2, dropout) for _ in range(n_res_blocks)])

        self._init_v_heads(in_dim=d_board, hidden_dim=d_board // 2, dropout=dropout)

    def synthesize_rule_weights(
        self, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Run the Static Rule Hypernetwork ONCE per game/hand to generate specialist NNUE weights."""
        B = xg.shape[0]
        g_static = xg.index_select(1, self._static_g_idx)  # (B, 22)
        cl_active = (xcl[:, :, 0] < 0.5).unsqueeze(-1).to(xg.dtype)  # (B, 4, 1)
        cl_h = self.rule_cl_enc(xcl[:, :, :_STATIC_CL_DIM]) * cl_active
        cl_mean = cl_h.sum(dim=1) / cl_active.sum(dim=1).clamp_min(1.0)
        cl_max = cl_h.masked_fill(cl_active < 0.5, -1e4).max(dim=1).values
        cl_max = torch.where(cl_active.sum(dim=1) > 0.5, cl_max, torch.zeros_like(cl_max))

        s_static = xs.index_select(2, self._static_s_idx)  # (B, 4, 2)
        su_h = self.rule_su_enc(s_static)  # (B, 4, 64)
        su_mean = su_h.mean(dim=1)
        su_max = su_h.max(dim=1).values

        z_rule = self.rule_trunk(torch.cat([g_static, cl_mean, cl_max, su_mean, su_max], dim=-1))  # (B, d_rule)
        R = self.rank
        return {
            "z_rule": z_rule,
            "c1_u": self.hyper_card_u(z_rule).view(B, self.d_card, R),
            "c1_v": self.hyper_card_v(z_rule).view(B, self.card_in_dim, R),
            "c1_b": self.hyper_card_b(z_rule),
            "c2_u": self.hyper_card2_u(z_rule).view(B, self.d_card, R),
            "c2_v": self.hyper_card2_v(z_rule).view(B, self.d_card * 4, R),
            "c2_b": self.hyper_card2_b(z_rule),
            "b_u": self.hyper_board_u(z_rule).view(B, self.d_board, R),
            "b_v": self.hyper_board_v(z_rule).view(B, self.d_board, R),
            "b_b": self.hyper_board_b(z_rule),
            "film": self.hyper_film(z_rule).view(B, len(self.res_ffns), 2, self.d_board),
        }

    def _encode_board(
        self,
        xc: torch.Tensor,
        xs: torch.Tensor,
        xg: torch.Tensor,
        xcl: torch.Tensor,
        rw: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if rw is None:
            rw = self.synthesize_rule_weights(xs, xg, xcl)
        B = xc.shape[0]

        # Broadcast suit context (4 -> 52) & route dynamic active clauses onto member cards symmetrically
        s_ctx = self.suit_ctx_proj(xs).unsqueeze(2).expand(B, 4, 13, 64).reshape(B, 52, 64)
        cl_active = (xcl[:, :, 0] < 0.5).to(xc.dtype)  # (B, 4)
        cl_dyn = self.dyn_cl_proj(xcl) * cl_active.unsqueeze(-1)  # (B, 4, 64)
        cl_mem = (xc[:, :, 20:24] > 0.5).to(xc.dtype) * cl_active.unsqueeze(1)  # (B, 52, 4)
        c_cl = torch.einsum("bnk,bkd->bnd", cl_mem, cl_dyn)  # (B, 52, 64)
        c_in = torch.cat([xc, s_ctx, c_cl], dim=-1)  # (B, 52, card_in_dim)

        # Game-adapted 2-hop NNUE card encoder:
        # Hop 1 encodes each card; then inject equivariant suit (mean/max) + holder-hand (mean) context into Hop 2
        # so cards can reason about guards/voids/stoppers (e.g. protected Qs vs bare Qs) before final board pooling!
        h1 = F.gelu(self.card_ln1(self.card_l1(c_in, rw["c1_u"], rw["c1_v"], rw["c1_b"])))
        h1_su = h1.view(B, 4, 13, self.d_card)
        su_m1 = h1_su.mean(dim=2, keepdim=True).expand(B, 4, 13, self.d_card).reshape(B, 52, self.d_card)
        su_x1 = h1_su.max(dim=2, keepdim=True).values.expand(B, 4, 13, self.d_card).reshape(B, 52, self.d_card)

        seat_masks = (xc[:, :, 9:13] > 0.5)  # (B, 52, 4)
        sm_f = seat_masks.to(h1.dtype)
        seat_cnt1 = sm_f.sum(dim=1).clamp_min(1.0)
        seat_m1 = torch.einsum("bnc,bnd->bcd", sm_f, h1) / seat_cnt1.unsqueeze(-1)
        holder_m1 = torch.einsum("bnc,bcd->bnd", sm_f, seat_m1)

        h2_in = torch.cat([h1, su_m1, su_x1, holder_m1], dim=-1)
        h = h1 + F.gelu(self.card_ln2(self.card_l2(h2_in, rw["c2_u"], rw["c2_v"], rw["c2_b"])))  # (B, 52, d_card)

        # 1. Symmetric per-suit pooling (mean + max over 13 cards -> symmetric mean + max over 4 suits)
        h_su = h.view(B, 4, 13, self.d_card)
        su_emb = self.suit_agg(torch.cat([xs, h_su.mean(dim=2), h_su.max(dim=2).values], dim=-1))  # (B, 4, 192)
        su_pool = torch.cat([su_emb.mean(dim=1), su_emb.max(dim=1).values], dim=-1)  # (B, 384)

        # 2. Symmetric dynamic active clause summary (mean + max over active clauses)
        cl_mean = cl_dyn.sum(dim=1) / cl_active.sum(dim=1, keepdim=True).clamp_min(1.0)
        cl_max = cl_dyn.masked_fill(cl_active.unsqueeze(-1) < 0.5, -1e4).max(dim=1).values
        cl_max = torch.where(cl_active.sum(dim=1, keepdim=True) > 0.5, cl_max, torch.zeros_like(cl_max))
        cl_pool = torch.cat([cl_mean, cl_max], dim=-1)  # (B, 128)

        # 3. Exact per-seat hand pooling (xc[:, :, 9:13] = exact one-hot of seat holding each card!)
        seat_feats = []
        for p in range(4):
            mp = seat_masks[:, :, p]  # (B, 52)
            mp_f = mp.to(h.dtype).unsqueeze(-1)
            cnt = mp_f.sum(dim=1).clamp_min(1.0)
            s_mean = (h * mp_f).sum(dim=1) / cnt
            s_max = h.masked_fill(~mp.unsqueeze(-1), -1e4).max(dim=1).values
            s_max = torch.where(mp.any(dim=1, keepdim=True), s_max, torch.zeros_like(s_max))
            seat_feats.append(s_mean)
            seat_feats.append(s_max)
        seats_cat = torch.cat(seat_feats, dim=-1)  # (B, 8 * d_card)

        # 4. Current-trick & active-card summary
        trick_m = (xc[:, :, 13:16].sum(dim=-1) > 0.5)  # (B, 52)
        tm_f = trick_m.to(h.dtype).unsqueeze(-1)
        t_mean = (h * tm_f).sum(dim=1) / tm_f.sum(dim=1).clamp_min(1.0)
        all_max = h.max(dim=1).values

        z_rule = rw["z_rule"].expand(B, -1)
        board = self.board_in_proj(torch.cat([seats_cat, su_pool, cl_pool, t_mean, all_max, xg, z_rule], dim=-1))
        board = board + F.gelu(self.board_hyper_ln(self.board_hyper_layer(board, rw["b_u"], rw["b_v"], rw["b_b"])))

        film = rw["film"]  # (B_rw, n_res, 2, d_board)
        for i, (ln, ffn) in enumerate(zip(self.res_lns, self.res_ffns)):
            gamma = film[:, i, 0, :]
            beta = film[:, i, 1, :]
            y = ln(board) * (1.0 + gamma) + beta
            board = board + ffn(y)
        return board

    def forward_value_only(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor,
        rw: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self._readout_value_only(self._encode_board(xc, xs, xg, xcl, rw=rw))

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor):
        return self._readout_all(self._encode_board(xc, xs, xg, xcl))


# ---------------------------------------------------------------------------
# Contender 4 (Non-Transformer #2): Attention-Free Equivariant DeepSets-FiLM
# ---------------------------------------------------------------------------

class _EquivariantPoolBlock(nn.Module):
    """Attention-free block: exact within-suit (max/mean) + within-holder-seat (max/mean) + global FiLM."""

    def __init__(self, d: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.d = d
        self.ln1 = nn.LayerNorm(d)
        # Concatenate: [self(d), suit_mean(d), suit_max(d), holder_mean(d), holder_max(d)] -> SwiGLU -> d
        self.mix = nn.Sequential(
            nn.Linear(d * 5, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
        )
        self.film_proj = nn.Linear(d, d * 2)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = SwiGLU(d, int(d * 2.5), dropout)

        # Global + Suit update
        self.g_ln = nn.LayerNorm(d)
        self.g_upd = nn.Sequential(nn.Linear(d * 3, d * 2), nn.GELU(), nn.Linear(d * 2, d))

    def forward(
        self,
        h: torch.Tensor,           # (B, 52, d)
        g: torch.Tensor,           # (B, d)
        seat_masks: torch.Tensor,  # (B, 52, 4) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = h.shape[0]
        x = self.ln1(h)

        # 1. Exact within-suit mean & max (4 suits x 13 cards)
        x_su = x.view(B, 4, 13, self.d)
        su_mean = x_su.mean(dim=2, keepdim=True).expand(B, 4, 13, self.d).reshape(B, 52, self.d)
        su_max = x_su.max(dim=2, keepdim=True).values.expand(B, 4, 13, self.d).reshape(B, 52, self.d)

        # 2. Exact within-holder-seat mean & max (broadcast back to each card's holder!)
        sm_f = seat_masks.to(x.dtype)  # (B, 52, 4)
        counts = sm_f.sum(dim=1).clamp_min(1.0)  # (B, 4)
        # seat_means: (B, 4, d)
        seat_means = torch.einsum("bnc,bnd->bcd", sm_f, x) / counts.unsqueeze(-1)
        holder_mean = torch.einsum("bnc,bcd->bnd", sm_f, seat_means)

        # seat_maxes: (B, 4, d)
        seat_max_list = []
        for p in range(4):
            mp = seat_masks[:, :, p]  # (B, 52)
            mx = x.masked_fill(~mp.unsqueeze(-1), -1e4).max(dim=1).values
            mx = torch.where(mp.any(dim=1, keepdim=True), mx, torch.zeros_like(mx))
            seat_max_list.append(mx)
        seat_maxes = torch.stack(seat_max_list, dim=1)  # (B, 4, d)
        holder_max = torch.einsum("bnc,bcd->bnd", sm_f, seat_maxes)

        # 3. Rule/Global FiLM modulation
        gamma, beta = self.film_proj(self.g_ln(g)).chunk(2, dim=-1)  # (B, d)
        mixed = self.mix(torch.cat([x, su_mean, su_max, holder_mean, holder_max], dim=-1))
        h = h + mixed * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        h = h + self.ffn(self.ln2(h))

        # 4. Update global context from card mean + card max
        g = g + self.g_upd(torch.cat([self.g_ln(g), h.mean(dim=1), h.max(dim=1).values], dim=-1))
        return h, g


class DeepSetsFiLMContender(_VHeadsMixin):
    """Non-Transformer #2: Pure Attention-Free Equivariant DeepSets-FiLM Network (~8.5M params).

    Zero Q/K/V attention! Uses exact max/mean pooling across suits, holder hands, and active clauses,
    modulated by rule-conditioned FiLM gates. Strictly 4! * (13!)^4 suit- & rank-power-equivariant.
    """

    def __init__(self, d: int = 288, n_layers: int = 8, dropout: float = 0.08) -> None:
        super().__init__()
        self.d = d
        self.card_in = nn.Sequential(nn.Linear(UTT4_VC_DIM + 64 + 64, d), nn.GELU(), nn.Linear(d, d))
        self.suit_in = nn.Sequential(nn.Linear(UTT4_VS_DIM, 64), nn.GELU(), nn.Linear(64, 64))
        self.clause_in = nn.Sequential(nn.Linear(UTT4_CL_DIM, 64), nn.GELU(), nn.Linear(64, 64))
        self.glob_in = nn.Sequential(nn.Linear(UTT4_VG_DIM + 64 * 2 + 64 * 2, d), nn.GELU(), nn.Linear(d, d))

        self.blocks = nn.ModuleList([_EquivariantPoolBlock(d, dropout=dropout) for _ in range(n_layers)])
        self.ln_c = nn.LayerNorm(d)
        self.ln_g = nn.LayerNorm(d)

        # Final readout: [global(d), 4 seats x (mean+max) compressed, suit max/mean] -> 3*d
        self.seat_out = nn.Sequential(nn.Linear(4 * d * 2, d), nn.GELU(), nn.Linear(d, d))
        self._init_v_heads(in_dim=d * 3, hidden_dim=d, dropout=dropout)

    def _encode(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> torch.Tensor:
        B = xc.shape[0]
        s_e = self.suit_in(xs)  # (B, 4, 64)
        s_exp = s_e.unsqueeze(2).expand(B, 4, 13, 64).reshape(B, 52, 64)

        cl_active = (xcl[:, :, 0] < 0.5).to(xc.dtype)  # (B, 4)
        cl_e = self.clause_in(xcl) * cl_active.unsqueeze(-1)  # (B, 4, 64)
        # Route active clause embeddings directly onto their member cards (xc[:, :, 20:24])!
        cl_mem = (xc[:, :, 20:24] > 0.5).to(xc.dtype) * cl_active.unsqueeze(1)  # (B, 52, 4)
        c_cl = torch.einsum("bnk,bkd->bnd", cl_mem, cl_e)  # (B, 52, 64)

        h = self.card_in(torch.cat([xc, s_exp, c_cl], dim=-1))  # (B, 52, d)

        cl_mean = cl_e.sum(dim=1) / cl_active.sum(dim=1, keepdim=True).clamp_min(1.0)
        cl_max = cl_e.masked_fill(cl_active.unsqueeze(-1) < 0.5, -1e4).max(dim=1).values
        cl_max = torch.where(cl_active.sum(dim=1, keepdim=True) > 0.5, cl_max, torch.zeros_like(cl_max))
        g = self.glob_in(torch.cat([xg, s_e.mean(dim=1), s_e.max(dim=1).values, cl_mean, cl_max], dim=-1))

        seat_masks = (xc[:, :, 9:13] > 0.5)  # (B, 52, 4)
        for blk in self.blocks:
            h, g = blk(h, g, seat_masks)

        h = self.ln_c(h)
        g = self.ln_g(g)

        sm_f = seat_masks.to(h.dtype)
        seat_feats = []
        for p in range(4):
            mp = seat_masks[:, :, p]
            mp_f = mp.to(h.dtype).unsqueeze(-1)
            seat_feats.append((h * mp_f).sum(dim=1) / mp_f.sum(dim=1).clamp_min(1.0))
            mx = h.masked_fill(~mp.unsqueeze(-1), -1e4).max(dim=1).values
            seat_feats.append(torch.where(mp.any(dim=1, keepdim=True), mx, torch.zeros_like(mx)))
        seat_vec = self.seat_out(torch.cat(seat_feats, dim=-1))
        return torch.cat([g, seat_vec, h.max(dim=1).values], dim=-1)

    def forward_value_only(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> torch.Tensor:
        return self._readout_value_only(self._encode(xc, xs, xg, xcl))

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor):
        return self._readout_all(self._encode(xc, xs, xg, xcl))


# ---------------------------------------------------------------------------
# Contender 5: Hyper-Transformer (14M Transformer + Static Rule Hypernet)
# ---------------------------------------------------------------------------

class _HyperRelAttnBlockV6(nn.Module):
    """11-relation Card-Transformer block with Rule-Generated Relation Biases + DiT-style AdaLN FiLM gates."""

    def __init__(self, cfg: UTT4BackboneConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.dropout = float(cfg.dropout)
        self.qk_norm = bool(cfg.qk_norm)

        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model * 3, bias=False)
        if self.qk_norm:
            self.q_norm = nn.LayerNorm(self.d_head)
            self.k_norm = nn.LayerNorm(self.d_head)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.proj_drop = nn.Dropout(cfg.dropout)
        self.rel_bias = nn.Parameter(torch.zeros(cfg.n_heads, NUM_RELATIONS_V6))

        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_dim, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,               # (B, 61, D)
        base_onehot: torch.Tensor,     # (11, 3721)
        dyn_masks_flat: torch.Tensor,  # (B, 4, 3721)
        key_mask_bias: torch.Tensor,   # (B, 1, 1, 61)
        delta_rel: torch.Tensor,       # (B_rw, H, 11) where B_rw in {1, B}
        adaln: torch.Tensor,           # (B_rw, 4, D): [gamma1, beta1, gamma2, beta2]
    ) -> torch.Tensor:
        B, T, D = x.shape
        B_rw = delta_rel.shape[0]
        g1 = adaln[:, 0, :].unsqueeze(1)
        b1 = adaln[:, 1, :].unsqueeze(1)
        g2 = adaln[:, 2, :].unsqueeze(1)
        b2 = adaln[:, 3, :].unsqueeze(1)

        h = self.ln1(x) * (1.0 + g1) + b1
        q, k, v = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        rb = (self.rel_bias.unsqueeze(0) + delta_rel).to(dtype=q.dtype)  # (B_rw, H, 11)
        base = torch.matmul(rb, base_onehot.to(dtype=q.dtype)).view(B_rw, self.n_heads, T, T)
        dd = torch.stack(
            [
                rb[:, :, 2] - rb[:, :, 0],
                rb[:, :, 3] - rb[:, :, 0],
                rb[:, :, 8] - rb[:, :, 0],
                rb[:, :, 10] - rb[:, :, 0],
            ],
            dim=2,
        )  # (B_rw, H, 4)
        delta = torch.matmul(dd, dyn_masks_flat.to(dtype=q.dtype)).view(B, self.n_heads, T, T)
        bias = base + delta + key_mask_bias.to(dtype=q.dtype)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout if (self.training and q.device.type != "mps") else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj_drop(self.proj(out))
        x = x + self.ffn(self.ln2(x) * (1.0 + g2) + b2)
        return x


class HyperTransformerVContender(_VHeadsMixin):
    """14M 11-Relation Card-Transformer + Lightweight Static Rule Hypernetwork (AdaLN + Rule Relation Biases).

    Zero MCTS overhead when cached:
      - Static Rule Hypernetwork reads ONLY static hand-rule features ONCE per hand (bit-exact invariant across
        every trick/node of a hand!) and synthesizes:
          1. Per-layer, per-head 11-relation attention bias shifts (lets heads rewire higher/lower/clause/trick
             graph edges per ruleset — e.g. Hearts vs Spades vs Oh Hell vs Zero-Shot First Ten Doubles!)
          2. DiT-style per-layer AdaLN (gamma1, beta1, gamma2, beta2) modulation gates!
      - Strictly 4! * (13!)^4 suit- and rank-power-equivariant.
    """

    def __init__(self, cfg: UTT4BackboneConfig, d_rule: int = 128) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_rule = d_rule
        d = cfg.d_model

        self.register_buffer("_static_g_idx", torch.tensor(_STATIC_G_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("_static_s_idx", torch.tensor(_STATIC_S_IDX, dtype=torch.long), persistent=False)

        # ---- 1. Static Rule Hypernetwork (~1.8M params, runs ONCE per hand!) ----
        self.rule_cl_enc = nn.Sequential(nn.Linear(_STATIC_CL_DIM, 128), nn.GELU(), nn.Linear(128, 128))
        self.rule_su_enc = nn.Sequential(nn.Linear(len(_STATIC_S_IDX), 64), nn.GELU(), nn.Linear(64, 64))
        rule_in_dim = len(_STATIC_G_IDX) + 128 * 2 + 64 * 2
        self.rule_trunk = nn.Sequential(
            nn.Linear(rule_in_dim, d_rule),
            nn.LayerNorm(d_rule),
            nn.GELU(),
            nn.Linear(d_rule, d_rule),
            nn.LayerNorm(d_rule),
            nn.GELU(),
        )
        self.hyper_rel_bias = nn.Linear(d_rule, cfg.n_layers * cfg.n_heads * NUM_RELATIONS_V6)
        self.hyper_adaln = nn.Linear(d_rule, cfg.n_layers * 4 * d)
        # Near-zero DiT init so step 0 behaves cleanly like a standard Transformer while passing grads on step 1
        for m in (self.hyper_rel_bias, self.hyper_adaln):
            nn.init.normal_(m.weight, std=1e-3)
            nn.init.zeros_(m.bias)

        # ---- 2. Exact 61-Token Card-Transformer V Backbone ----
        self.card_proj = nn.Sequential(nn.Linear(UTT4_VC_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.suit_proj = nn.Sequential(nn.Linear(UTT4_VS_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.clause_proj = nn.Sequential(nn.Linear(UTT4_CL_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.glob_proj = nn.Sequential(nn.Linear(UTT4_VG_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)

        self.blocks = nn.ModuleList([_HyperRelAttnBlockV6(cfg) for _ in range(cfg.n_layers)])
        self.ln_out = nn.LayerNorm(d)

        base = torch.zeros(NUM_TOKENS_V6, NUM_TOKENS_V6, dtype=torch.long)
        for i in range(NUM_TOKENS_V6):
            base[i, i] = 1
        for su in range(4):
            s_tok = 52 + su
            for r in range(13):
                c = su * 13 + r
                base[c, s_tok] = 4
                base[s_tok, c] = 5
            base[s_tok, 60] = 7
            base[60, s_tok] = 7
        for c in range(52):
            base[c, 60] = 6
            base[60, c] = 6
        for k in range(4):
            c_tok = 56 + k
            base[c_tok, 60] = 9
            base[60, c_tok] = 9
        base_oh = F.one_hot(base.view(-1), num_classes=NUM_RELATIONS_V6).float().transpose(0, 1).contiguous()
        self.register_buffer("_base_onehot", base_oh, persistent=False)

        same_suit = torch.zeros(52, 52, dtype=torch.bool)
        for su in range(4):
            same_suit[su * 13 : (su + 1) * 13, su * 13 : (su + 1) * 13] = True
        self.register_buffer("_same_suit", same_suit, persistent=False)
        self.register_buffer("_not_eye52", ~torch.eye(52, dtype=torch.bool), persistent=False)

        self._init_v_heads(in_dim=d * 3, hidden_dim=d, dropout=cfg.dropout)

    def synthesize_rule_weights(
        self, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Run the Static Rule Hypernetwork ONCE per hand to synthesize relation biases + AdaLN gates."""
        B = xg.shape[0]
        g_static = xg.index_select(1, self._static_g_idx)
        cl_active = (xcl[:, :, 0] < 0.5).unsqueeze(-1).to(xg.dtype)
        cl_h = self.rule_cl_enc(xcl[:, :, :_STATIC_CL_DIM]) * cl_active
        cl_mean = cl_h.sum(dim=1) / cl_active.sum(dim=1).clamp_min(1.0)
        cl_max = cl_h.masked_fill(cl_active < 0.5, -1e4).max(dim=1).values
        cl_max = torch.where(cl_active.sum(dim=1) > 0.5, cl_max, torch.zeros_like(cl_max))

        s_static = xs.index_select(2, self._static_s_idx)
        su_h = self.rule_su_enc(s_static)
        su_mean = su_h.mean(dim=1)
        su_max = su_h.max(dim=1).values

        z_rule = self.rule_trunk(torch.cat([g_static, cl_mean, cl_max, su_mean, su_max], dim=-1))
        L, H, D = self.cfg.n_layers, self.cfg.n_heads, self.cfg.d_model
        return {
            "delta_rel": self.hyper_rel_bias(z_rule).view(B, L, H, NUM_RELATIONS_V6),
            "adaln": self.hyper_adaln(z_rule).view(B, L, 4, D),
        }

    def _encode_pool(
        self,
        xc: torch.Tensor,
        xs: torch.Tensor,
        xg: torch.Tensor,
        xcl: torch.Tensor,
        rw: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if rw is None:
            rw = self.synthesize_rule_weights(xs, xg, xcl)
        B = xc.shape[0]
        c_e = self.card_proj(xc) + self.type_emb[0]
        s_e = self.suit_proj(xs) + self.type_emb[1]
        cl_e = self.clause_proj(xcl) + self.type_emb[2]
        g_e = self.glob_proj(xg).unsqueeze(1) + self.type_emb[3]
        x = torch.cat([c_e, s_e, cl_e, g_e], dim=1)

        pw = xc[:, :, 0]
        diff = pw.unsqueeze(2) - pw.unsqueeze(1)
        ss = self._same_suit.unsqueeze(0)

        dyn = xc.new_zeros((B, 4, NUM_TOKENS_V6, NUM_TOKENS_V6))
        dyn[:, 0, :52, :52] = (ss & (diff > 1e-4)).to(xc.dtype)
        dyn[:, 1, :52, :52] = (ss & (diff < -1e-4)).to(xc.dtype)

        cl_mem = xc[:, :, 20:24] > 0.5
        cl_active = xcl[:, :, 0] < 0.5
        link = (cl_mem & cl_active.unsqueeze(1)).to(xc.dtype)
        dyn[:, 2, :52, 56:60] = link
        dyn[:, 2, 56:60, :52] = link.transpose(1, 2)

        tidx = xc[:, :, 24]
        played_mask = tidx > 1e-4
        same_t = (
            played_mask.unsqueeze(2)
            & played_mask.unsqueeze(1)
            & ((tidx.unsqueeze(2) - tidx.unsqueeze(1)).abs() < 1e-4)
            & self._not_eye52.unsqueeze(0)
        )
        dyn[:, 3, :52, :52] = same_t.to(xc.dtype)

        dyn_masks_flat = dyn.view(B, 4, NUM_TOKENS_V6 * NUM_TOKENS_V6)
        key_bias = xc.new_zeros((B, 1, 1, NUM_TOKENS_V6))
        key_bias[:, 0, 0, 56:60] = torch.where(cl_active, 0.0, -1e4)

        delta_rel = rw["delta_rel"]
        adaln = rw["adaln"]
        for i, blk in enumerate(self.blocks):
            x = blk(x, self._base_onehot, dyn_masks_flat, key_bias, delta_rel[:, i], adaln[:, i])
        toks = self.ln_out(x)
        return torch.cat(
            [toks[:, 60, :], toks[:, 52:56, :].mean(dim=1), toks[:, 56:60, :].mean(dim=1)],
            dim=-1,
        )

    def forward_value_only(
        self,
        xc: torch.Tensor,
        xs: torch.Tensor,
        xg: torch.Tensor,
        xcl: torch.Tensor,
        rw: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self._readout_value_only(self._encode_pool(xc, xs, xg, xcl, rw=rw))

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor):
        return self._readout_all(self._encode_pool(xc, xs, xg, xcl))


# ---------------------------------------------------------------------------
# Factory Registry for the Bake-Off & UTT v6
# ---------------------------------------------------------------------------

def build_v6_contender(name: str) -> nn.Module:
    key = name.strip().lower()
    if key in ("baseline_3m_tf", "tf_3m", "baseline"):
        return TransformerVContender(
            UTT4BackboneConfig(d_model=192, n_heads=6, n_layers=6, ffn_dim=512, dropout=0.08, qk_norm=True)
        )
    if key in ("scaled_14m_tf", "tf_14m", "scaled"):
        # d=384, L=8, h=8, ffn=768 (SwiGLU 3-proj) -> 14.12M params, Tensor-Core-friendly multiples of 64!
        return TransformerVContender(
            UTT4BackboneConfig(d_model=384, n_heads=8, n_layers=8, ffn_dim=768, dropout=0.08, qk_norm=True)
        )
    if key in ("hyper_14m_tf", "hyper_tf", "hyper_transformer"):
        # 14.12M Transformer + ~1.76M Static Rule Hypernetwork (AdaLN + Rule-Generated 11-Relation Biases) -> ~15.88M
        return HyperTransformerVContender(
            UTT4BackboneConfig(d_model=384, n_heads=8, n_layers=8, ffn_dim=768, dropout=0.08, qk_norm=True),
            d_rule=128,
        )
    if key in ("hypernnue", "hyper_nnue", "hyper"):
        # ~15.27M total (Rule Hypernetwork runs ONCE/hand; fast 2-hop Specialist NNUE runs per MCTS leaf!)
        return HyperNNUEContender(d_card=160, d_rule=256, d_board=416, rank=16, n_res_blocks=4, dropout=0.08)
    if key in ("deepsets_film", "deepsets", "film"):
        # ~13.13M params, zero 61x61 attention matrices!
        return DeepSetsFiLMContender(d=224, n_layers=8, dropout=0.08)
    raise ValueError(f"Unknown contender: {name}")


ALL_CONTENDERS = ("baseline_3m_tf", "scaled_14m_tf", "hypernnue", "deepsets_film")
ALL_CONTENDERS_V6 = ("baseline_3m_tf", "scaled_14m_tf", "hyper_14m_tf", "hypernnue", "deepsets_film")
