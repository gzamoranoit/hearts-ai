"""UTT v6 Intuitive Student Architecture: Amortized Q_obs(s, a) + V_obs(s) + Q_bid(s, b) Card-Transformer.

Key upgrades over UTT v4 P:
  1. 51-bin unbiased HL-Gauss Q_obs(s, a) head per legal card ([-1.08, +1.08], sigma=0.030):
     Predicts the exact imperfect-information expected score of EVERY legal card in 1 forward pass!
     Enables Ruoss et al. (2024) Amortized Planning: pure N=0 argmax_a Q_obs(s, a) play.
  2. 51-bin unbiased HL-Gauss V_obs(s) head (4 seats): true partial-information state value.
  3. 51-bin unbiased HL-Gauss Q_bid(s, b) head (14 bids 0..13): distills 24-world plan_bid directly
     into single-pass N=0 bidding (argmax_b Q_bid(s, b)).
  4. Dynamic Relation #10 (Same-Past-Trick attention edge): connects cards played together on the
     same trick so the Transformer can reconstruct trick-by-trick play & opponent signaling.
  5. Identity-Extended Warm-Start (L=6 -> L=8, ~7.3M params): copies all P1_R09 weights identically
     into layers 0..5 and appends 2 zero-residual thinking layers (exact <1e-5 output identity at step 0!).
"""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utt_v4.c_backend import (
    UTT4_CL_DIM,
    UTT4_MAX_BIDS,
    UTT4_PC_DIM,
    UTT4_PG_DIM,
    UTT4_PS_DIM,
)
from utt_v4.transformer import (
    ModelEMA,
    SwiGLU,
    UTT4BackboneConfig,
    UTT4TransformerP,
)
from utt_v5.model import (
    HL51_EDGE_BOUND,
    HL51_NUM_BINS,
    HL51_SIGMA,
    hl_gauss_target_v5,
)

NUM_TOKENS_V6 = 61
NUM_RELATIONS_V6 = 11  # 0..9 from UTT v4 + 10 = same-past-trick dynamic edge

DEFAULT_V6_CFG = UTT4BackboneConfig(
    d_model=256,
    n_heads=8,
    n_layers=8,
    ffn_dim=688,
    dropout=0.08,
    qk_norm=True,
)


class _RelAttnBlockV6(nn.Module):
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
        dyn_masks_flat: torch.Tensor,  # (B, 4, 3721): higher, lower, clause_link, same_trick
        key_mask_bias: torch.Tensor,   # (B, 1, 1, 61)
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        rb = self.rel_bias.to(dtype=q.dtype)
        base = torch.matmul(rb, base_onehot.to(dtype=q.dtype)).view(1, self.n_heads, T, T)
        dd = torch.stack(
            [rb[:, 2] - rb[:, 0], rb[:, 3] - rb[:, 0], rb[:, 8] - rb[:, 0], rb[:, 10] - rb[:, 0]],
            dim=1,
        )
        delta = torch.matmul(dd.unsqueeze(0), dyn_masks_flat.to(dtype=q.dtype)).view(B, self.n_heads, T, T)
        bias = base + delta + key_mask_bias.to(dtype=q.dtype)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout if (self.training and q.device.type != "mps") else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj_drop(self.proj(out))
        x = x + self.ffn(self.ln2(x))
        return x


class UTT6CardTransformerBackbone(nn.Module):
    """61-token suit/rank-power equivariant Card-Transformer with 11-relation dynamic graph attention."""

    def __init__(self, cfg: UTT4BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.card_proj = nn.Sequential(nn.Linear(UTT4_PC_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.suit_proj = nn.Sequential(nn.Linear(UTT4_PS_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.clause_proj = nn.Sequential(nn.Linear(UTT4_CL_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.glob_proj = nn.Sequential(nn.Linear(UTT4_PG_DIM, d), nn.GELU(), nn.Linear(d, d))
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

        cl_mem = xc[:, :, 24:28] > 0.5
        cl_active = xcl[:, :, 0] < 0.5
        link = (cl_mem & cl_active.unsqueeze(1)).to(xc.dtype)
        dyn[:, 2, :52, 56:60] = link
        dyn[:, 2, 56:60, :52] = link.transpose(1, 2)

        # Dynamic Relation #10: two distinct cards played on the exact same past trick (cr[28] = trick_idx / H > 0)
        tidx = xc[:, :, 28]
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


class UTT6IntuitiveNet(nn.Module):
    """All-in-One Intuitive Trick-Taking Transformer with Amortized Q_obs(s, a) + V_obs + Q_bid."""

    def __init__(
        self,
        cfg: UTT4BackboneConfig | None = None,
        n_bins: int = HL51_NUM_BINS,
        edge_bound: float = HL51_EDGE_BOUND,
        hl_sigma: float = HL51_SIGMA,
    ) -> None:
        super().__init__()
        self.cfg = cfg or DEFAULT_V6_CFG
        self.n_bins = int(n_bins)
        self.edge_bound = float(edge_bound)
        self.hl_sigma = float(hl_sigma)
        d = self.cfg.d_model

        self.backbone = UTT6CardTransformerBackbone(self.cfg)

        # Per-card Amortized Q_obs(s, a) distributional head (51-bin HL-Gauss auxiliary representation)
        self.q_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, self.n_bins),
        )
        # Continuous Dueling Advantage head A_obs(s, a): infinite sub-bin precision for tight card rankings!
        # Q_dueling(s, a) = V_obs(s)[0] + (A_obs(s, a) - mean_legal(A_obs))
        self.adv_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 1),
        )
        # Learnable scale mapping point-unit A_obs -> policy logits (prevents scale tug-of-war with adv_mse!)
        self.log_adv_scale = nn.Parameter(torch.tensor(math.log(25.0), dtype=torch.float32))
        # Global 4-seat imperfect-information state value V_obs(s) (51-bin HL-Gauss)
        self.v_obs_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 4 * self.n_bins),
        )
        # Per-bid Amortized Q_bid(s, b) head: 51-bin HL-Gauss for bids 0..13!
        self.q_bid_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, UTT4_MAX_BIDS * self.n_bins),
        )

        # Standard UTT v4-compatible heads (warm-started directly from P1_R09!)
        self.act_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 1),
        )
        self.pass_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 1),
        )
        self.bid_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, UTT4_MAX_BIDS),
        )
        self.belief_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 4),
        )

        edges = torch.linspace(-self.edge_bound, self.edge_bound, self.n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", centers, persistent=False)

    def _split_features(self, toks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = toks.shape[0]
        c_tok = toks[:, :52, :]
        s_tok = toks[:, 52:56, :]
        cl_tok = toks[:, 56:60, :]
        g_tok = toks[:, 60, :]
        s_exp = s_tok.unsqueeze(2).expand(B, 4, 13, -1).reshape(B, 52, -1)
        g_exp = g_tok.unsqueeze(1).expand(B, 52, -1)
        f_card = torch.cat([c_tok, s_exp, g_exp], dim=-1)  # (B, 52, 3D)
        f_glob = torch.cat([g_tok, s_tok.mean(dim=1), cl_tok.mean(dim=1)], dim=-1)  # (B, 3D)
        return f_card, f_glob

    def expected_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return (F.softmax(logits.float(), dim=-1) * self.bin_centers).sum(dim=-1)

    def forward_play_q(
        self,
        xc: torch.Tensor,
        xs: torch.Tensor,
        xg: torch.Tensor,
        xcl: torch.Tensor,
        *,
        legal_mask: torch.Tensor | None = None,
        need_belief: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        toks = self.backbone(xc, xs, xg, xcl)
        f_card, f_glob = self._split_features(toks)
        q_logits = self.q_head(f_card)                       # (B, 52, 51)
        q_dist_exp = self.expected_from_logits(q_logits)     # (B, 52)
        adv_raw = self.adv_head(f_card).squeeze(-1).float()  # (B, 52)
        v_logits = self.v_obs_head(f_glob).view(-1, 4, self.n_bins)
        v_exp = self.expected_from_logits(v_logits)          # (B, 4)

        if legal_mask is not None:
            lm_f = legal_mask.to(dtype=adv_raw.dtype)
            adv_mean = (adv_raw * lm_f).sum(dim=-1, keepdim=True) / lm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            adv_centered = (adv_raw - adv_mean) * lm_f
        else:
            adv_centered = adv_raw - adv_raw.mean(dim=-1, keepdim=True)
        q_dueling = v_exp[:, 0:1] + adv_centered             # (B, 52)

        act_logits = self.act_head(f_card).squeeze(-1)       # (B, 52)
        bel_logits = self.belief_head(f_card) if need_belief else None
        return {
            "q_exp": q_dueling,
            "q_dist_exp": q_dist_exp,
            "q_logits": q_logits,
            "adv": adv_centered,
            "adv_raw": adv_raw,
            "v_exp": v_exp,
            "v_logits": v_logits,
            "act_logits": act_logits,
            "bel_logits": bel_logits,
        }

    def forward_pass(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> torch.Tensor:
        toks = self.backbone(xc, xs, xg, xcl)
        f_card, _ = self._split_features(toks)
        return self.pass_head(f_card).squeeze(-1)

    def forward_bid_q(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        toks = self.backbone(xc, xs, xg, xcl)
        _, f_glob = self._split_features(toks)
        qb_logits = self.q_bid_head(f_glob).view(-1, UTT4_MAX_BIDS, self.n_bins)
        qb_exp = self.expected_from_logits(qb_logits)        # (B, 14)
        bid_logits = self.bid_head(f_glob)                   # (B, 14)
        return qb_exp, qb_logits, bid_logits

    def forward_play(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor, *, need_belief: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """UTT4TransformerP-compatible play interface (returns act_logits, bel_logits)."""
        out = self.forward_play_q(xc, xs, xg, xcl, need_belief=need_belief)
        return out["act_logits"], out["bel_logits"]  # type: ignore[return-value]

    def forward_bid(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> torch.Tensor:
        _, _, bid_logits = self.forward_bid_q(xc, xs, xg, xcl)
        return bid_logits


def warmstart_utt6_from_utt4_p(
    p4: UTT4TransformerP,
    *,
    n_layers: int = 8,
    dropout: float = 0.08,
    device: str | torch.device = "cpu",
) -> UTT6IntuitiveNet:
    """Exact identity-extended warm-start from UTT v4 P (L=6 -> L=n_layers).

    Copies all shared projections, layers 0..5, and act/pass/bid/belief heads identically.
    Sets rel_bias[:, 10] = rel_bias[:, 0] (zero initial same-trick delta) and zero-initializes
    residual outputs of extra layers 6..n_layers-1 so step-0 outputs match P1_R09 to <1e-5!
    """
    src_cfg = p4.cfg
    assert n_layers >= src_cfg.n_layers
    dst_cfg = UTT4BackboneConfig(
        d_model=src_cfg.d_model,
        n_heads=src_cfg.n_heads,
        n_layers=int(n_layers),
        ffn_dim=src_cfg.ffn_dim,
        dropout=float(dropout),
        qk_norm=src_cfg.qk_norm,
    )
    net = UTT6IntuitiveNet(cfg=dst_cfg).to(device)
    p4_cpu = p4.detach() if hasattr(p4, "detach") else p4

    with torch.no_grad():
        net.backbone.card_proj.load_state_dict(p4_cpu.backbone.card_proj.state_dict())
        net.backbone.suit_proj.load_state_dict(p4_cpu.backbone.suit_proj.state_dict())
        net.backbone.clause_proj.load_state_dict(p4_cpu.backbone.clause_proj.state_dict())
        net.backbone.glob_proj.load_state_dict(p4_cpu.backbone.glob_proj.state_dict())
        net.backbone.type_emb.copy_(p4_cpu.backbone.type_emb.to(device))
        net.backbone.ln_out.load_state_dict(p4_cpu.backbone.ln_out.state_dict())

        # Copy existing layers 0..src_layers-1
        for i in range(src_cfg.n_layers):
            sb = p4_cpu.backbone.blocks[i]
            db = net.backbone.blocks[i]
            db.ln1.load_state_dict(sb.ln1.state_dict())
            db.qkv.load_state_dict(sb.qkv.state_dict())
            if dst_cfg.qk_norm:
                db.q_norm.load_state_dict(sb.q_norm.state_dict())
                db.k_norm.load_state_dict(sb.k_norm.state_dict())
            db.proj.load_state_dict(sb.proj.state_dict())
            db.ln2.load_state_dict(sb.ln2.state_dict())
            db.ffn.load_state_dict(sb.ffn.state_dict())
            rb_src = sb.rel_bias.to(device)
            db.rel_bias[:, :10].copy_(rb_src)
            db.rel_bias[:, 10].copy_(rb_src[:, 0])  # exact zero delta for Relation #10 at step 0!

        # Zero-init residual projections of appended layers (exact identity at step 0!)
        for i in range(src_cfg.n_layers, n_layers):
            db = net.backbone.blocks[i]
            db.proj.weight.zero_()
            db.proj.bias.zero_()
            db.ffn.w3.weight.zero_()

        # Copy compatible output heads + warm-start Dueling adv_head directly from P1_R09 act_head!
        net.act_head.load_state_dict(p4_cpu.act_head.state_dict())
        net.adv_head[0].load_state_dict(p4_cpu.act_head[0].state_dict())
        net.adv_head[3].weight.copy_(p4_cpu.act_head[3].weight.to(device) * 0.04)
        net.adv_head[3].bias.copy_(p4_cpu.act_head[3].bias.to(device) * 0.04)
        net.pass_head.load_state_dict(p4_cpu.pass_head.state_dict())
        net.bid_head.load_state_dict(p4_cpu.bid_head.state_dict())
        net.belief_head.load_state_dict(p4_cpu.belief_head.state_dict())

    net.to(device).eval()
    return net


def save_utt6_ckpt(
    path: str | Path,
    net: UTT6IntuitiveNet,
    ema: ModelEMA | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = net._orig_mod if hasattr(net, "_orig_mod") else net
    payload: dict[str, Any] = {
        "arch": "utt_v6_amortized_q",
        "cfg": asdict(m.cfg),
        "n_bins": m.n_bins,
        "edge_bound": m.edge_bound,
        "hl_sigma": m.hl_sigma,
        "state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()},
    }
    if ema is not None:
        payload["ema_state_dict"] = {k: v.detach().cpu() for k, v in ema.ema.state_dict().items()}
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_utt6_ckpt(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    use_ema: bool = True,
) -> tuple[UTT6IntuitiveNet, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = UTT4BackboneConfig(**ckpt["cfg"])
    net = UTT6IntuitiveNet(
        cfg=cfg,
        n_bins=int(ckpt.get("n_bins", HL51_NUM_BINS)),
        edge_bound=float(ckpt.get("edge_bound", HL51_EDGE_BOUND)),
        hl_sigma=float(ckpt.get("hl_sigma", HL51_SIGMA)),
    )
    sd = ckpt["ema_state_dict"] if (use_ema and "ema_state_dict" in ckpt) else ckpt["state_dict"]
    net.load_state_dict(sd)
    net.to(device).eval()
    return net, ckpt
