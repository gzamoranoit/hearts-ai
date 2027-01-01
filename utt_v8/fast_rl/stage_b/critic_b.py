"""Native Four-Seat Training Critic (`Pool13SeatBaselineV2`) & PUCT Search Adapters for Stage B.

Extends `Pool13SeatBaseline` cleanly while preserving 100% weight & optimizer compatibility with
Stage A's frozen 28-tensor `baseline_state`:
  - Preserves `margin_head` (acting-seat scalar competitive margin for PPO GAE continuity) and
    `trick_head` (auxiliary masked additional-trick CE).
  - Adds a parallel per-seat `pay4_head` reading `[p_tok[:, s], h_mix]` (224-dim -> 64 -> 1)
    to predict all 4 active seats' terminal payoffs `pay_rel[0..3]` in a SINGLE in-distribution
    (`off = 0`) forward pass!
  - Enforces exact partner symmetry (`0.5 * (v0 + v2)` & `0.5 * (v1 + v3)`) when `team_mode == 1`
    and strict zero masking on inactive seats (`public[:, 4:8] < 0`).
  - Supports controlled gradient routing:
      * `detach_pay4_trunk = True`  during initial warmup blocks (e.g. blocks 501..525) so the
        randomly initialized `pay4_head` aligns cleanly with zero shock to `margin_head`.
      * `detach_pay4_trunk = False` thereafter with controlled loss weights (`w_pay4 = 0.35`,
        `w_opp_diff = 0.50`) so `Pool13SeatBaselineV2`'s trunk learns true opponent differentiation
        across 16M additional hands (still 100% detached from `CardPool13Actor` & `rule_encoder`!).
  - Provides verified PUCT `eval_override_fn` adapters for:
      * `arm_d` (frozen reference)
      * `pay4_native` (single-pass 4-seat `pay4_head` directly)
      * `margin_scalar` (single-pass `margin_head` with exact 2p/2v2 conversion)
      * `hybrid_scalar_opp` (Astra §3 constant-shift adapter: acting seat = `margin_head`,
        opponent differences = `pay4_head`, shifted by common constant into `[-1, 1]` with zero
        rescaling whenever `span <= 2.0`, tracking any `span > 2.0` occurrences).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utt_v4.c_backend import UTT4_CL_DIM, UTT4_MAX_CLAUSES, UTT4_PC_DIM, UTT4_PG_DIM, UTT4_PS_DIM
from utt_v7.full.table import BID, PLAY
from utt_v7.scale.model import contract_curve
from utt_v8.engine import c_extract_public_batch, c_pack_mask_batch
from utt_v8.fast_rl.critic_crossover import (
    acting_margin_to_puct_vrel,
    eval_arm_d_on_v,
    load_critic_bridge_lib,
)
from utt_v8.fast_rl.models_fast import (
    CardPool13Actor,
    Pool13SeatBaseline,
    _seat_stats_p_base,
    build_private_owner_masks,
    extract_actor_trick_bounds,
    load_fast_ckpt,
)
from utt_v8.models import RuleContext


class Pool13SeatBaselineV2(Pool13SeatBaseline):
    """Stage B native 4-seat critic preserving all 28 Stage A `Pool13SeatBaseline` tensors + parallel `pay4_head`."""

    def __init__(
        self,
        dc: int = 48,
        dm: int = 96,
        d_cl: int = 32,
        d_rule: int = 128,
        d_suit: int = 64,
        pay4_hidden: int = 64,
    ) -> None:
        super().__init__(dc=dc, dm=dm, d_cl=d_cl, d_rule=d_rule, d_suit=d_suit)
        # Parallel per-seat terminal payoff predictor (linear output; clamped to [-1, +1] only at PUCT inference!)
        self.pay4_head = nn.Sequential(
            nn.LayerNorm(dm + 128),
            nn.Linear(dm + 128, int(pay4_hidden)),
            nn.SiLU(),
            nn.Linear(int(pay4_hidden), 1),
        )

    def stage_a_parameters(self) -> list[nn.Parameter]:
        """Exact original 28 Stage A parameters in identical order (for 100% opt_base state continuity)."""
        return [p for n, p in self.named_parameters() if not n.startswith("pay4_head.")]

    def pay4_parameters(self) -> list[nn.Parameter]:
        """Newly added `pay4_head` parameters (kept in a separate optimizer / param group)."""
        return list(self.pay4_head.parameters())

    def load_from_stage_a_state_dict(self, stage_a_sd: dict[str, torch.Tensor]) -> dict[str, list[str]]:
        """Load Stage A's 28 tensors strictly, verifying ONLY `pay4_head.*` keys are newly initialized."""
        res = self.load_state_dict(stage_a_sd, strict=False)
        unexpected = list(res.unexpected_keys)
        missing = list(res.missing_keys)
        if unexpected:
            raise ValueError(f"Unexpected keys when migrating Stage A baseline: {unexpected}")
        non_pay4_missing = [k for k in missing if not k.startswith("pay4_head.")]
        if non_pay4_missing:
            raise ValueError(f"Missing non-pay4 keys when migrating Stage A baseline: {non_pay4_missing}")
        if not missing:
            raise ValueError("Expected pay4_head.* to be newly initialized when migrating from Stage A!")
        return {"missing_initialized": missing, "unexpected": unexpected}

    def forward_with_pay4(
        self,
        pc: torch.Tensor,
        ps: torch.Tensor,
        pg: torch.Tensor,
        pcl: torch.Tensor,
        phase: torch.Tensor,
        public: torch.Tensor,
        bel_target: torch.Tensor,
        rule_ctx: RuleContext,
        *,
        need_tricks: bool = False,
        need_pay4: bool = True,
        detach_pay4_trunk: bool = False,
        precomputed_owners: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_bnds: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run shared trunk once; emit `(margin (B,), t_logits (B,4,14)|None, pay4 (B,4)|None)`."""
        B = pc.shape[0]
        dev = pc.device
        dtype = pc.dtype

        s_emb = rule_ctx.suit_emb.detach()
        c_emb_r = rule_ctx.clause_emb.detach()
        g_emb = rule_ctx.glob_emb.detach()

        if precomputed_owners is not None:
            owners_4p, stock_mask = precomputed_owners
        else:
            owners_4p, stock_mask = build_private_owner_masks(pc, pg, bel_target)
        cl_active = (pcl[:, :, 0] < 0.5).to(dtype)
        cl_emb = self.cl_proj(torch.cat([pcl[:, :, :12], c_emb_r], dim=-1)) * cl_active.unsqueeze(-1)

        c_idx = torch.arange(52, device=dev)[None, :, None]
        card_flags = (c_idx == public[:, None, 9:11]).to(dtype)
        pc_base = torch.cat([pc[:, :, :24], pc[:, :, 28:], card_flags, owners_4p, stock_mask], dim=-1)
        card_cl = torch.einsum("bck,bkd->bcd", pc[:, :, 24:28], cl_emb)

        film = self.suit_film(s_emb).repeat_interleave(13, dim=1)
        scale, shift = film.chunk(2, dim=-1)
        card_h = self.card_mlp(self.card_in(torch.cat([pc_base, card_cl], dim=-1)) * (1.0 + scale) + shift)

        hs = card_h.view(B, 4, 13, self.dc)
        unp_s = (owners_4p.sum(dim=-1) + stock_mask.squeeze(-1)).clamp(0.0, 1.0).view(B, 4, 13, 1)
        s_sum = (hs * unp_s).sum(dim=2)
        s_cnt = unp_s.sum(dim=2) / 13.0
        s_max = hs.masked_fill(unp_s < 0.5, -1e4).max(dim=2).values
        s_max = torch.where(s_cnt > 0, s_max, torch.zeros_like(s_max))
        s_tok = self.suit_in(torch.cat([s_sum, s_max, s_cnt, ps, s_emb], dim=-1))

        p_sum = torch.einsum("bcd,bcp->bpd", card_h, owners_4p)
        p_raw_cnt = owners_4p.sum(dim=1).unsqueeze(-1)
        p_mean = p_sum / p_raw_cnt.clamp_min(1.0)
        p_cnt = p_raw_cnt / 13.0

        seat_cl_prog = pcl[:, :, 12:24].view(B, 4, 3, 4).permute(0, 3, 1, 2)
        seat_cl_h = self.seat_cl_proj(
            torch.cat([cl_emb[:, None, :, :].expand(B, 4, 4, self.d_cl), seat_cl_prog], dim=-1)
        ) * cl_active[:, None, :, None]
        seat_cl_sum = seat_cl_h.sum(dim=2)

        seat_active = public[:, 4:8] >= 0
        seat_base = _seat_stats_p_base(pg, public)
        p_tok = self.seat_in(torch.cat([p_sum, p_mean, p_cnt, seat_base, seat_cl_sum], dim=-1))
        p_tok = p_tok * seat_active[:, :, None].to(p_tok.dtype)

        z0 = torch.zeros((B, 1), device=dev, dtype=torch.long)
        play_curve = contract_curve(pg, pcl, public, phase, z0).squeeze(1) * (phase != BID)[:, None].to(dtype)
        cl_sum = cl_emb.sum(dim=1)
        cl_any = cl_active.sum(dim=1, keepdim=True) > 0.5
        cl_max = cl_emb.masked_fill(cl_active.unsqueeze(-1) < 0.5, -1e4).max(dim=1).values
        cl_max = torch.where(cl_any, cl_max, torch.zeros_like(cl_max))
        ph_oh = F.one_hot(phase.long(), 3).to(dtype)
        g_tok = self.glob_in(torch.cat([pg, ph_oh, g_emb, cl_sum, cl_max, play_curve], dim=-1))

        h_mix = self.mix(torch.cat([g_tok, s_tok.mean(1), s_tok.amax(1), p_tok.reshape(B, 4 * self.dm)], dim=-1))
        margin = self.margin_head(h_mix).float().squeeze(-1)

        t_logits: torch.Tensor | None = None
        if need_tricks:
            t_raw = self.trick_head(torch.cat([p_tok, h_mix[:, None, :].expand(B, 4, -1)], dim=-1)).float()
            bnds = precomputed_bnds if precomputed_bnds is not None else extract_actor_trick_bounds(pc, pg, owners_4p)
            t_logits = t_raw.masked_fill(~bnds["feas_add"], -1e4)

        pay4: torch.Tensor | None = None
        if need_pay4:
            pt_in = p_tok.detach() if detach_pay4_trunk else p_tok
            hm_in = h_mix.detach() if detach_pay4_trunk else h_mix
            raw4 = self.pay4_head(torch.cat([pt_in, hm_in[:, None, :].expand(B, 4, -1)], dim=-1)).float().squeeze(-1)
            # Enforce exact partner symmetry on shared-payoff 2v2 partnership rules (pg[:, 28] > 0.5)
            is_team = pg[:, 28:29] > 0.5  # (B, 1)
            t0 = 0.5 * (raw4[:, 0:1] + raw4[:, 2:3])
            t1 = 0.5 * (raw4[:, 1:2] + raw4[:, 3:4])
            sym4 = torch.cat([t0, t1, t0, t1], dim=-1)
            pay4 = torch.where(is_team, sym4, raw4) * seat_active.float()

        return margin, t_logits, pay4

    def forward(
        self,
        pc: torch.Tensor,
        ps: torch.Tensor,
        pg: torch.Tensor,
        pcl: torch.Tensor,
        phase: torch.Tensor,
        public: torch.Tensor,
        bel_target: torch.Tensor,
        rule_ctx: RuleContext,
        *,
        need_tricks: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Drop-in compatibility with Stage A `Pool13SeatBaseline.forward`."""
        margin, t_logits, _ = self.forward_with_pay4(
            pc, ps, pg, pcl, phase, public, bel_target, rule_ctx,
            need_tricks=need_tricks, need_pay4=False,
        )
        return margin, t_logits


# ---------------------------------------------------------------------------
# Native 4-Seat Loss (Per-Seat Payoff MSE + Explicit Opponent-Differentiation MSE)
# ---------------------------------------------------------------------------

def compute_pay4_losses(
    pay4_pred: torch.Tensor,   # (B, 4) float32 (team-symmetrized, inactive-masked)
    pay4_tgt: torch.Tensor,    # (B, 4) float32 terminal payoffs in acting-seat relative order
    pg: torch.Tensor,          # (B, 64) float32
    public: torch.Tensor,      # (B, 11) int64
    *,
    w_opp_diff: float = 0.50,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked per-seat payoff MSE + explicit within-position opponent-differentiation MSE.

    Directly addresses Astra's finding that scalar-margin training leaves opponent differentiation
    at r ~ 0.18 (and ~0.00 on Hearts):
      - `l_pay4`: MSE across all active seats (acting + opponents; partner-tied on 2v2).
      - `l_opp_diff`: on 3p/4p individual games (`np >= 3` and `team_mode == 0`), MSE on
        within-position centered opponent differences `(v_j - mean_{k>0} v_k)` for `j = 1..np-1`.
    """
    seat_active = (public[:, 4:8] >= 0).float()  # (B, 4)
    np_cnt = seat_active.sum(dim=1)              # (B,)
    is_team = pg[:, 28] > 0.5                    # (B,)

    sq_err = (pay4_pred - pay4_tgt) ** 2
    l_pay4 = (sq_err * seat_active).sum() / seat_active.sum().clamp_min(1.0)

    # Opponent differentiation on 3p/4p individual games (seats 1..np-1)
    is_indiv_multi = (np_cnt >= 2.5) & (~is_team)
    opp_mask = seat_active.clone()
    opp_mask[:, 0] = 0.0
    opp_mask = opp_mask * is_indiv_multi[:, None].float()
    opp_cnt = opp_mask.sum(dim=1, keepdim=True)  # (B, 1): 2 or 3 on active rows, 0 otherwise

    if opp_mask.sum() > 0.5:
        p_opp_mean = (pay4_pred * opp_mask).sum(dim=1, keepdim=True) / opp_cnt.clamp_min(1.0)
        y_opp_mean = (pay4_tgt * opp_mask).sum(dim=1, keepdim=True) / opp_cnt.clamp_min(1.0)
        p_diff = (pay4_pred - p_opp_mean) * opp_mask
        y_diff = (pay4_tgt - y_opp_mean) * opp_mask
        l_opp_diff = ((p_diff - y_diff) ** 2 * opp_mask).sum() / opp_mask.sum().clamp_min(1.0)

        with torch.no_grad():
            sel = opp_mask > 0.5
            pv = p_diff[sel]
            yv = y_diff[sel]
            if pv.numel() > 2 and pv.std() > 1e-6 and yv.std() > 1e-6:
                r_opp = float(((pv * yv).mean() / (pv.std() * yv.std())).item())
            else:
                r_opp = 0.0
    else:
        l_opp_diff = pay4_pred.new_tensor(0.0)
        r_opp = 0.0

    total = l_pay4 + float(w_opp_diff) * l_opp_diff
    stats = {
        "pay4_mse": float(l_pay4.detach().item()),
        "pay4_opp_diff_mse": float(l_opp_diff.detach().item()),
        "pay4_opp_diff_r": round(r_opp, 4),
    }
    return total, stats


# ---------------------------------------------------------------------------
# Constant-Shift Hybrid Adapter (Astra §3) & Stage B PUCT Override Factory
# ---------------------------------------------------------------------------

def hybrid_scalar_and_pay4_opp_to_vrel(
    m0_scalar: np.ndarray,  # (B,) acting-seat competitive margin from `margin_head`
    pay4: np.ndarray,       # (B, 4) per-seat payoffs from `pay4_head`
    np_arr: np.ndarray,     # (B,) num_players in {2, 3, 4}
    team_arr: np.ndarray,   # (B,) bool/uint8 team_mode
) -> tuple[np.ndarray, int]:
    """Astra §3 constant-shift adapter: acting margin from `margin_head`, opponent diffs from `pay4_head`.

    For 2p and 4p team: exact `acting_margin_to_puct_vrel(m0_scalar)`.
    For 3p/4p individual (`n >= 3, team == 0`):
      - Center opponent payoffs on their own mean: `opp_c = pay4[1:n] - mean(pay4[1:n])`.
      - Form raw payoff vector `u = [m0, opp_c[0], ..., opp_c[n-2]]` (so `u[0] - mean(u[1:n]) == m0`
        and `u[j] - u[k] == pay4[j] - pay4[k]` for all opponents `j, k >= 1`!).
      - Shift ALL active seats by common constant `c = -0.5 * (max(u) + min(u))` (which leaves
        `utt4_relative_values` 100% invariant!). Whenever `span = max(u) - min(u) <= 2.0`, every
        entry lands strictly inside `[-1, +1]` with ZERO clipping and ZERO rescaling!
      - If `span > 2.0`, scales `u + c` down by `2.0 / span` and increments `n_span_gt2`.
    """
    B = len(m0_scalar)
    v_out = np.zeros((B, 4), dtype=np.float32)
    n_span_gt2 = 0
    for i in range(B):
        n = int(np_arr[i])
        tm = bool(team_arr[i])
        if n == 2 or (n == 4 and tm):
            v_out[i] = acting_margin_to_puct_vrel(m0_scalar[i : i + 1], np_arr[i : i + 1], team_arr[i : i + 1])[0]
        else:
            m0 = float(np.clip(m0_scalar[i], -2.0, 2.0))
            opp_raw = pay4[i, 1:n].astype(np.float64)
            opp_c = opp_raw - opp_raw.mean()
            u = np.empty(n, dtype=np.float64)
            u[0] = m0
            u[1:n] = opp_c
            u_min = float(u.min())
            u_max = float(u.max())
            span = u_max - u_min
            u_shift = u - 0.5 * (u_max + u_min)
            if span > 2.0 + 1e-6:
                n_span_gt2 += 1
                u_shift = u_shift * (2.0 / span)
            v_out[i, :n] = np.clip(u_shift, -1.0, 1.0).astype(np.float32)
    return v_out, n_span_gt2


@torch.inference_mode()
def eval_baseline_v2_on_p(
    baseline: Pool13SeatBaselineV2,
    rule_encoder: nn.Module,
    pc: np.ndarray,
    ps: np.ndarray,
    pg: np.ndarray,
    pcl: np.ndarray,
    pub: np.ndarray,
    bel: np.ndarray,
    device: torch.device,
    *,
    chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Single in-distribution `off=0` pass returning `(margin (B,), pay4 (B, 4))`."""
    N = len(pc)
    m_out = np.zeros(N, dtype=np.float32)
    p4_out = np.zeros((N, 4), dtype=np.float32)
    baseline.eval()
    rule_encoder.eval()
    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        pc_t = torch.as_tensor(pc[lo:hi], device=device, dtype=torch.float32)
        ps_t = torch.as_tensor(ps[lo:hi], device=device, dtype=torch.float32)
        pg_t = torch.as_tensor(pg[lo:hi], device=device, dtype=torch.float32)
        cl_t = torch.as_tensor(pcl[lo:hi], device=device, dtype=torch.float32)
        pub_t = torch.as_tensor(pub[lo:hi].astype(np.int64), device=device, dtype=torch.long)
        bel_t = torch.as_tensor(bel[lo:hi], device=device, dtype=torch.long)
        ph_t = torch.full((hi - lo,), PLAY, device=device, dtype=torch.long)
        rctx = rule_encoder(ps_t, pg_t, cl_t)
        m, _, p4 = baseline.forward_with_pay4(pc_t, ps_t, pg_t, cl_t, ph_t, pub_t, bel_t, rctx, need_tricks=False, need_pay4=True)
        m_out[lo:hi] = m.cpu().numpy()
        p4_out[lo:hi] = p4.cpu().numpy()
    return m_out, p4_out


def make_stage_b_puct_override(
    actor_net: CardPool13Actor,
    device: torch.device,
    *,
    critic_kind: str,  # "arm_d" | "pay4_native" | "margin_scalar" | "hybrid_scalar_opp"
    arm_d_net: nn.Module | None = None,
    baseline_v2: Pool13SeatBaselineV2 | None = None,
    chunk: int = 512,
    verify_abi_once: bool = True,
    telemetry_out: dict[str, int] | None = None,
):
    """Build a PUCT `eval_override_fn` for Stage B native 4-seat critic & Arm D comparisons."""
    lib = load_critic_bridge_lib()
    verified_abi = {"done": not verify_abi_once}
    if telemetry_out is not None:
        telemetry_out.setdefault("n_leaves", 0)
        telemetry_out.setdefault("n_span_gt2", 0)

    @torch.inference_mode()
    def _eval_actor(pc, ps, pg, pcl, pm, obs, need_bel):
        B = len(pc)
        lm_u64 = np.zeros(B, dtype=np.uint64)
        for c in range(52):
            lm_u64 |= (pm[:, c].astype(np.uint64) << np.uint64(c))
        opts, val = c_pack_mask_batch(lm_u64)
        pub = c_extract_public_batch(obs, np.full(B, PLAY, dtype=np.int32))
        p52 = np.zeros((B, 52), dtype=np.float32)
        b_out = np.zeros((B, 52, 4), dtype=np.float32) if need_bel else None
        for i in range(0, B, chunk):
            j = min(B, i + chunk)
            pc_t = torch.as_tensor(pc[i:j], device=device, dtype=torch.float32)
            ps_t = torch.as_tensor(ps[i:j], device=device, dtype=torch.float32)
            pg_t = torch.as_tensor(pg[i:j], device=device, dtype=torch.float32)
            cl_t = torch.as_tensor(pcl[i:j], device=device, dtype=torch.float32)
            o_t = torch.as_tensor(opts[i:j], device=device, dtype=torch.long)
            v_t = torch.as_tensor(val[i:j], device=device, dtype=torch.bool)
            ph_t = torch.full((j - i,), PLAY, device=device, dtype=torch.long)
            pub_t = torch.as_tensor(pub[i:j], device=device, dtype=torch.long)
            z, bel = actor_net(pc_t, ps_t, pg_t, cl_t, o_t, v_t, ph_t, pub_t, only=PLAY, need_belief=need_bel)
            probs = z.float().masked_fill(~v_t, -1e9).softmax(-1).cpu().numpy()
            ri, ci = np.nonzero(val[i:j] > 0)
            p52[i + ri, opts[i:j][ri, ci].astype(np.int64)] = probs[ri, ci]
            p52[i:j] *= (pm[i:j] > 0)
            if need_bel and bel is not None:
                b_out[i:j] = bel.float().softmax(-1).cpu().numpy()
        return p52, b_out

    def _extract_leaves(puct_self, nv: int):
        pc = np.empty((nv, 52, UTT4_PC_DIM), dtype=np.float32)
        ps = np.empty((nv, 4, UTT4_PS_DIM), dtype=np.float32)
        pg = np.empty((nv, UTT4_PG_DIM), dtype=np.float32)
        cl = np.empty((nv, UTT4_MAX_CLAUSES, UTT4_CL_DIM), dtype=np.float32)
        pub = np.empty((nv, 11), dtype=np.int8)
        bel = np.empty((nv, 52), dtype=np.uint8)
        np_a = np.empty(nv, dtype=np.uint8)
        tm_a = np.empty(nv, dtype=np.uint8)
        got = lib.c_cb_extract_leaves_acting(
            puct_self._h,
            pc.ctypes.data, ps.ctypes.data, pg.ctypes.data, cl.ctypes.data,
            pub.ctypes.data, bel.ctypes.data, np_a.ctypes.data, tm_a.ctypes.data, 0,
        )
        assert got == nv
        if not verified_abi["done"] and nv > 0:
            max_diff = float(np.max(np.abs(pg - puct_self.vg[:nv])))
            if max_diff > 1e-6:
                raise RuntimeError(f"UTT4PuctBatch ABI verification FAILED: max |pg - vg| = {max_diff}")
            verified_abi["done"] = True
        return pc, ps, pg, cl, pub, bel, np_a, tm_a

    def _override(puct_self, nv, np_, neval, want_bel):
        v_arr = p_arr = b_arr = None
        if np_ > 0:
            ppos = puct_self.p_pos[:np_]
            is_r = puct_self.p_is_root[:np_] > 0
            p_arr = np.zeros((np_, 52), dtype=np.float32)
            b_arr = np.zeros((np_, 52, 4), dtype=np.float32) if want_bel else None
            if is_r.any():
                ri = ppos[is_r]
                pr, br = _eval_actor(
                    puct_self.pc[ri], puct_self.ps[ri], puct_self.pg[ri], puct_self.pcl[ri],
                    puct_self.pm[ri], puct_self.obs_buf[ri], want_bel,
                )
                p_arr[is_r] = pr
                if want_bel and br is not None:
                    b_arr[is_r] = br
            if (~is_r).any():
                ii = ppos[~is_r]
                pi, _ = _eval_actor(
                    puct_self.pc[ii], puct_self.ps[ii], puct_self.pg[ii], puct_self.pcl[ii],
                    puct_self.pm[ii], puct_self.obs_buf[ii], False,
                )
                p_arr[~is_r] = pi

        if nv > 0:
            if telemetry_out is not None:
                telemetry_out["n_leaves"] += int(nv)
            if critic_kind == "arm_d":
                assert arm_d_net is not None
                v_arr = eval_arm_d_on_v(
                    arm_d_net, puct_self.vc[:nv], puct_self.vs[:nv], puct_self.vg[:nv], puct_self.vcl[:nv],
                    device, chunk=chunk,
                )
            else:
                assert baseline_v2 is not None
                pc, ps, pg, cl, pub, bel, np_a, tm_a = _extract_leaves(puct_self, nv)
                m0, p4 = eval_baseline_v2_on_p(
                    baseline_v2, actor_net.rule_encoder, pc, ps, pg, cl, pub, bel, device, chunk=chunk,
                )
                if critic_kind == "pay4_native":
                    v_arr = np.clip(p4, -1.0, 1.0).astype(np.float32)
                elif critic_kind == "margin_scalar":
                    v_arr = acting_margin_to_puct_vrel(m0, np_a, tm_a)
                elif critic_kind == "hybrid_scalar_opp":
                    v_arr, n_gt2 = hybrid_scalar_and_pay4_opp_to_vrel(m0, p4, np_a, tm_a)
                    if telemetry_out is not None:
                        telemetry_out["n_span_gt2"] += int(n_gt2)
                else:
                    raise ValueError(f"Unknown Stage B critic_kind: {critic_kind}")
        return v_arr, p_arr, b_arr

    return _override


def load_stage_b_ckpt(
    path: Path,
    *,
    device: torch.device | str = "cpu",
    load_baseline: bool = False,
) -> tuple[CardPool13Actor, Pool13SeatBaselineV2 | None, dict[str, Any]]:
    """Load any Stage B (or Stage A) fast-RL checkpoint cleanly, returning `Pool13SeatBaselineV2`."""
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    actor, _, meta = load_fast_ckpt(Path(path), device=device, load_baseline=False)
    base: Pool13SeatBaselineV2 | None = None
    if load_baseline and "baseline_state" in ck:
        base = Pool13SeatBaselineV2().to(device)
        bs = ck["baseline_state"]
        if any(k.startswith("pay4_head.") for k in bs.keys()):
            base.load_state_dict(bs, strict=True)
        else:
            base.load_from_stage_a_state_dict(bs)
        base.eval()
    return actor, base, meta
