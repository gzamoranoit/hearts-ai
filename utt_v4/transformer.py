"""Asymmetric 61-Token UTT v4 Card-Transformers (SwiGLU + Fused QK-Norm + HL-Gauss/Factorized V + BidHead P + Dual EMA).

Default L4 Sweet-Spot Sizes (validated in pre-flight bake-off):
  - UTT4TransformerV: d=192, L=6, h=6, ffn=512 (SwiGLU + fused LayerNorm QK-Norm, ~3.2M params + EMA)
      * 21-bin HL-Gauss distributional value head (exact expectation E[V] in [-1, 1] for MCTS!)
      * 14-class exact final trick-count distribution head (0..13)
      * 4x4 per-clause trigger prediction head (BCE)
      * Moon outcome auxiliary head
  - UTT4TransformerP: d=256, L=6, h=8, ffn=688 (SwiGLU + fused LayerNorm QK-Norm, ~5.5M params + EMA)
      * Action Policy head (52 legal cards)
      * PassHead (opponent pass modeling)
      * BidHead (opponent & partner bid modeling, 0..13)
      * BeliefHead (52 cards x [rel+1, rel+2, rel+3, undealt stub])

Exact 4! * (13!)^4 suit- and rank-power-permutation invariance + 100% zero-atomic relative attention bias.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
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
    UTT4_MAX_CLAUSES,
    UTT4_PC_DIM,
    UTT4_PG_DIM,
    UTT4_PS_DIM,
    UTT4_VC_DIM,
    UTT4_VG_DIM,
    UTT4_VS_DIM,
)

NUM_TOKENS = 61
NUM_RELATIONS = 10
HL_NUM_BINS = 21
HL_SIGMA = 0.075


@dataclass
class UTT4BackboneConfig:
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 6
    ffn_dim: int = 512
    dropout: float = 0.12
    qk_norm: bool = True


DEFAULT_V_CFG = UTT4BackboneConfig(d_model=192, n_heads=6, n_layers=6, ffn_dim=512, dropout=0.12, qk_norm=True)
DEFAULT_P_CFG = UTT4BackboneConfig(d_model=256, n_heads=8, n_layers=6, ffn_dim=688, dropout=0.10, qk_norm=True)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, ffn_dim * 2, bias=False)
        self.w3 = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(self.drop(F.silu(a) * b)))


class _RelAttnBlockV4(nn.Module):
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
            # Fused LayerNorm avoids PyTorch's unfused fp16 RMSNorm fallback!
            self.q_norm = nn.LayerNorm(self.d_head)
            self.k_norm = nn.LayerNorm(self.d_head)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.proj_drop = nn.Dropout(cfg.dropout)
        self.rel_bias = nn.Parameter(torch.zeros(cfg.n_heads, NUM_RELATIONS))

        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_dim, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,              # (B, 61, D)
        base_onehot: torch.Tensor,    # (10, 3721)
        dyn_masks_flat: torch.Tensor, # (B, 3, 3721)
        key_mask_bias: torch.Tensor,  # (B, 1, 1, 61)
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
        dd = torch.stack([rb[:, 2] - rb[:, 0], rb[:, 3] - rb[:, 0], rb[:, 8] - rb[:, 0]], dim=1)
        delta = torch.matmul(dd.unsqueeze(0), dyn_masks_flat.to(dtype=q.dtype)).view(B, self.n_heads, T, T)
        bias = base + delta + key_mask_bias.to(dtype=q.dtype)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj_drop(self.proj(out))
        x = x + self.ffn(self.ln2(x))
        return x


class UTT4CardTransformerBackbone(nn.Module):
    """61-token suit- and rank-power-equivariant SwiGLU + QK-Norm Card-Transformer backbone."""

    def __init__(self, card_dim: int, suit_dim: int, glob_dim: int, clause_dim: int, cfg: UTT4BackboneConfig, cl_off: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.cl_off = cl_off
        d = cfg.d_model

        self.card_proj = nn.Sequential(nn.Linear(card_dim, d), nn.GELU(), nn.Linear(d, d))
        self.suit_proj = nn.Sequential(nn.Linear(suit_dim, d), nn.GELU(), nn.Linear(d, d))
        self.clause_proj = nn.Sequential(nn.Linear(clause_dim, d), nn.GELU(), nn.Linear(d, d))
        self.glob_proj = nn.Sequential(nn.Linear(glob_dim, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)

        self.blocks = nn.ModuleList([_RelAttnBlockV4(cfg) for _ in range(cfg.n_layers)])
        self.ln_out = nn.LayerNorm(d)

        base = torch.zeros(NUM_TOKENS, NUM_TOKENS, dtype=torch.long)
        for i in range(NUM_TOKENS):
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
        base_oh = F.one_hot(base.view(-1), num_classes=NUM_RELATIONS).float().transpose(0, 1).contiguous()
        self.register_buffer("_base_onehot", base_oh, persistent=False)

        same_suit = torch.zeros(52, 52, dtype=torch.bool)
        for su in range(4):
            same_suit[su * 13 : (su + 1) * 13, su * 13 : (su + 1) * 13] = True
        self.register_buffer("_same_suit", same_suit, persistent=False)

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

        dyn = xc.new_zeros((B, 3, NUM_TOKENS, NUM_TOKENS))
        dyn[:, 0, :52, :52] = (ss & (diff > 1e-4)).to(xc.dtype)
        dyn[:, 1, :52, :52] = (ss & (diff < -1e-4)).to(xc.dtype)

        cl_mem = xc[:, :, self.cl_off : self.cl_off + 4] > 0.5
        cl_active = xcl[:, :, 0] < 0.5
        link = (cl_mem & cl_active.unsqueeze(1)).to(xc.dtype)
        dyn[:, 2, :52, 56:60] = link
        dyn[:, 2, 56:60, :52] = link.transpose(1, 2)
        dyn_masks_flat = dyn.view(B, 3, NUM_TOKENS * NUM_TOKENS)

        key_bias = xc.new_zeros((B, 1, 1, NUM_TOKENS))
        key_bias[:, 0, 0, 56:60] = torch.where(cl_active, 0.0, -1e4)

        for blk in self.blocks:
            x = blk(x, self._base_onehot, dyn_masks_flat, key_bias)
        return self.ln_out(x)


def hl_gauss_target(y: torch.Tensor, edges: torch.Tensor, sigma: float = HL_SIGMA) -> torch.Tensor:
    """Convert scalar targets y in [-1, 1] into smooth categorical HL-Gauss distributions over K bins."""
    y_c = y.clamp(-1.0, 1.0).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges.view(1, 1, -1) - y_c) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-7)
    return probs / probs.sum(dim=-1, keepdim=True)


class UTT4TransformerV(nn.Module):
    """Distributional & Factorized Value Card-Transformer (Default: d=192, L=6, ~3.2M params)."""

    def __init__(self, cfg: UTT4BackboneConfig | None = None, n_bins: int = HL_NUM_BINS) -> None:
        super().__init__()
        self.cfg = cfg or DEFAULT_V_CFG
        self.n_bins = int(n_bins)
        d = self.cfg.d_model
        self.backbone = UTT4CardTransformerBackbone(UTT4_VC_DIM, UTT4_VS_DIM, UTT4_VG_DIM, UTT4_CL_DIM, self.cfg, cl_off=20)

        self.val_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 4 * self.n_bins),
        )
        self.trick_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, 4 * 14),
        )
        self.clause_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, 4 * UTT4_MAX_CLAUSES),
        )
        self.aux_moon = nn.Sequential(
            nn.Linear(d * 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.register_buffer("bin_centers", torch.linspace(-1.0, 1.0, self.n_bins), persistent=False)
        self.register_buffer("bin_edges", torch.linspace(-1.05, 1.05, self.n_bins + 1), persistent=False)

    def forward_value_only(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> torch.Tensor:
        """Fast MCTS inference path: skips trick/clause/moon auxiliary heads."""
        toks = self.backbone(xc, xs, xg, xcl)
        h = torch.cat([toks[:, 60, :], toks[:, 52:56, :].mean(dim=1), toks[:, 56:60, :].mean(dim=1)], dim=-1)
        v_logits = self.val_head(h).view(-1, 4, self.n_bins)
        return (F.softmax(v_logits.float(), dim=-1) * self.bin_centers).sum(dim=-1)

    def forward(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        toks = self.backbone(xc, xs, xg, xcl)
        h = torch.cat([toks[:, 60, :], toks[:, 52:56, :].mean(dim=1), toks[:, 56:60, :].mean(dim=1)], dim=-1)
        v_logits = self.val_head(h).view(-1, 4, self.n_bins)
        t_logits = self.trick_head(h).view(-1, 4, 14)
        c_logits = self.clause_head(h).view(-1, 4, UTT4_MAX_CLAUSES)
        moon_l = self.aux_moon(h)
        v_exp = (F.softmax(v_logits.float(), dim=-1) * self.bin_centers).sum(dim=-1)
        return v_exp, v_logits, t_logits, c_logits, moon_l


class UTT4TransformerP(nn.Module):
    """Multi-Task Policy + PassHead + BidHead + BeliefHead Card-Transformer (Default: d=256, L=6, ~5.5M params)."""

    def __init__(self, cfg: UTT4BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DEFAULT_P_CFG
        d = self.cfg.d_model
        self.backbone = UTT4CardTransformerBackbone(UTT4_PC_DIM, UTT4_PS_DIM, UTT4_PG_DIM, UTT4_CL_DIM, self.cfg, cl_off=24)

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

    def forward_play(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor, *, need_belief: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fast MCTS inference path: skips unused PassHead & BidHead MLPs."""
        B = xc.shape[0]
        toks = self.backbone(xc, xs, xg, xcl)
        s_exp = toks[:, 52:56, :].unsqueeze(2).expand(B, 4, 13, -1).reshape(B, 52, -1)
        g_exp = toks[:, 60, :].unsqueeze(1).expand(B, 52, -1)
        f_card = torch.cat([toks[:, :52, :], s_exp, g_exp], dim=-1)
        act_logits = self.act_head(f_card).squeeze(-1)
        bel_logits = self.belief_head(f_card) if need_belief else None
        return act_logits, bel_logits

    def forward_pass(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> torch.Tensor:
        B = xc.shape[0]
        toks = self.backbone(xc, xs, xg, xcl)
        s_exp = toks[:, 52:56, :].unsqueeze(2).expand(B, 4, 13, -1).reshape(B, 52, -1)
        g_exp = toks[:, 60, :].unsqueeze(1).expand(B, 52, -1)
        f_card = torch.cat([toks[:, :52, :], s_exp, g_exp], dim=-1)
        return self.pass_head(f_card).squeeze(-1)

    def forward_bid(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> torch.Tensor:
        toks = self.backbone(xc, xs, xg, xcl)
        f_glob = torch.cat([toks[:, 60, :], toks[:, 52:56, :].mean(dim=1), toks[:, 56:60, :].mean(dim=1)], dim=-1)
        return self.bid_head(f_glob)

    def forward(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = xc.shape[0]
        toks = self.backbone(xc, xs, xg, xcl)
        c_tok = toks[:, :52, :]
        s_tok = toks[:, 52:56, :]
        cl_tok = toks[:, 56:60, :]
        g_tok = toks[:, 60, :]

        s_exp = s_tok.unsqueeze(2).expand(B, 4, 13, -1).reshape(B, 52, -1)
        g_exp = g_tok.unsqueeze(1).expand(B, 52, -1)
        f_card = torch.cat([c_tok, s_exp, g_exp], dim=-1)  # (B, 52, 3D)
        f_glob = torch.cat([g_tok, s_tok.mean(dim=1), cl_tok.mean(dim=1)], dim=-1)  # (B, 3D)

        act_logits = self.act_head(f_card).squeeze(-1)   # (B, 52)
        pass_logits = self.pass_head(f_card).squeeze(-1) # (B, 52)
        bid_logits = self.bid_head(f_glob)               # (B, 14)
        belief_logits = self.belief_head(f_card)         # (B, 52, 4)
        return act_logits, pass_logits, bid_logits, belief_logits


class ModelEMA:
    """Exponential Moving Average tracker for BOTH V and P (eliminates round-to-round policy/pass jitter)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        src = model._orig_mod if hasattr(model, "_orig_mod") else model
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for p_ema, p_src in zip(self.ema.parameters(), src.parameters()):
            p_ema.mul_(d).add_(p_src.detach(), alpha=1.0 - d)
        for b_ema, b_src in zip(self.ema.buffers(), src.buffers()):
            b_ema.copy_(b_src)


def count_parameters(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def save_utt4_ckpt(
    path: str | Path,
    v_net: UTT4TransformerV,
    p_net: UTT4TransformerP,
    v_ema: ModelEMA | None = None,
    p_ema: ModelEMA | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vm = v_net._orig_mod if hasattr(v_net, "_orig_mod") else v_net
    pm = p_net._orig_mod if hasattr(p_net, "_orig_mod") else p_net
    payload: dict[str, Any] = {
        "arch": "utt_v4_dist_swiglu_transformer",
        "v_cfg": asdict(vm.cfg),
        "p_cfg": asdict(pm.cfg),
        "n_bins": vm.n_bins,
        "v_state_dict": {k: v.detach().cpu() for k, v in vm.state_dict().items()},
        "p_state_dict": {k: v.detach().cpu() for k, v in pm.state_dict().items()},
    }
    if v_ema is not None:
        payload["v_ema_state_dict"] = {k: v.detach().cpu() for k, v in v_ema.ema.state_dict().items()}
    if p_ema is not None:
        payload["p_ema_state_dict"] = {k: v.detach().cpu() for k, v in p_ema.ema.state_dict().items()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_utt4_ckpt(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    use_ema: bool = True,
) -> tuple[UTT4TransformerV, UTT4TransformerP, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    v_cfg = UTT4BackboneConfig(**ckpt["v_cfg"])
    p_cfg = UTT4BackboneConfig(**ckpt["p_cfg"])
    n_bins = int(ckpt.get("n_bins", HL_NUM_BINS))
    v_net = UTT4TransformerV(v_cfg, n_bins=n_bins)
    p_net = UTT4TransformerP(p_cfg)
    v_sd = ckpt["v_ema_state_dict"] if (use_ema and "v_ema_state_dict" in ckpt) else ckpt["v_state_dict"]
    p_sd = ckpt["p_ema_state_dict"] if (use_ema and "p_ema_state_dict" in ckpt) else ckpt["p_state_dict"]
    v_net.load_state_dict(v_sd)
    p_net.load_state_dict(p_sd)
    v_net.to(device).eval()
    p_net.to(device).eval()
    return v_net, p_net, ckpt


class _VInferWrap(nn.Module):
    def __init__(self, mod: UTT4TransformerV) -> None:
        super().__init__()
        self.mod = mod

    def forward(self, vc: torch.Tensor, vs: torch.Tensor, vg: torch.Tensor, vcl: torch.Tensor) -> torch.Tensor:
        return self.mod.forward_value_only(vc, vs, vg, vcl)


class _PPlayWrap(nn.Module):
    def __init__(self, mod: UTT4TransformerP, need_belief: bool = True) -> None:
        super().__init__()
        self.mod = mod
        self.need_belief = need_belief

    def forward(
        self, pc: torch.Tensor, ps: torch.Tensor, pg: torch.Tensor, pcl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.mod.forward_play(pc, ps, pg, pcl, need_belief=self.need_belief)


def make_gpu_eval_fns_v4(
    v_net: UTT4TransformerV,
    p_net: UTT4TransformerP,
    device: torch.device,
    *,
    use_amp: bool = True,
    return_belief: bool = True,
    compile_cuda: bool = False,
):
    """Build fast batched GPU evaluators `(eval_v, eval_p, eval_pass, eval_bid)` for UTT v4."""
    dev_type = device.type
    if dev_type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif dev_type == "mps":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.bfloat16
        use_amp = False

    v_call: nn.Module = _VInferWrap(v_net)
    p_call: nn.Module = _PPlayWrap(p_net, need_belief=return_belief)
    if compile_cuda and dev_type == "cuda":
        v_call = torch.compile(v_call, dynamic=True)
        p_call = torch.compile(p_call, dynamic=True)

    def eval_v(vc: np.ndarray, vs: np.ndarray, vg: np.ndarray, vcl: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            t_vc = torch.from_numpy(vc).to(device, non_blocking=True)
            t_vs = torch.from_numpy(vs).to(device, non_blocking=True)
            t_vg = torch.from_numpy(vg).to(device, non_blocking=True)
            t_vcl = torch.from_numpy(vcl).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    v_exp = v_call(t_vc, t_vs, t_vg, t_vcl)
            else:
                v_exp = v_call(t_vc, t_vs, t_vg, t_vcl)
            return v_exp.float().clamp(-1.0, 1.0).cpu().numpy()

    def eval_p(
        pc: np.ndarray, ps: np.ndarray, pg: np.ndarray, pcl: np.ndarray, pm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        with torch.inference_mode():
            t_pc = torch.from_numpy(pc).to(device, non_blocking=True)
            t_ps = torch.from_numpy(ps).to(device, non_blocking=True)
            t_pg = torch.from_numpy(pg).to(device, non_blocking=True)
            t_pcl = torch.from_numpy(pcl).to(device, non_blocking=True)
            t_pm = torch.from_numpy(pm > 0).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    act_l, bel_l = p_call(t_pc, t_ps, t_pg, t_pcl)
            else:
                act_l, bel_l = p_call(t_pc, t_ps, t_pg, t_pcl)
            act_l = act_l.float().masked_fill(~t_pm, -1e9)
            probs = torch.softmax(act_l, dim=-1).cpu().numpy()
            if not return_belief or bel_l is None:
                return probs, None
            bel_l = bel_l.float()
            seat_ok = t_pg[:, 45:48] > 0.5
            stub_ok = t_pg[:, 49:50] > 1e-6
            cls_ok = torch.cat([seat_ok, stub_ok], dim=-1)
            bel_l = bel_l.masked_fill(~cls_ok.unsqueeze(1), -1e9)
            bel_probs = torch.softmax(bel_l, dim=-1).cpu().numpy()
            return probs, bel_probs

    def eval_pass(
        pc: np.ndarray, ps: np.ndarray, pg: np.ndarray, pcl: np.ndarray, hm: np.ndarray
    ) -> np.ndarray:
        with torch.inference_mode():
            t_pc = torch.from_numpy(pc).to(device, non_blocking=True)
            t_ps = torch.from_numpy(ps).to(device, non_blocking=True)
            t_pg = torch.from_numpy(pg).to(device, non_blocking=True)
            t_pcl = torch.from_numpy(pcl).to(device, non_blocking=True)
            t_hm = torch.from_numpy(hm > 0).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    pass_l = p_net.forward_pass(t_pc, t_ps, t_pg, t_pcl)
            else:
                pass_l = p_net.forward_pass(t_pc, t_ps, t_pg, t_pcl)
            return pass_l.float().masked_fill(~t_hm, -1e9).cpu().numpy()

    def eval_bid(
        pc: np.ndarray, ps: np.ndarray, pg: np.ndarray, pcl: np.ndarray, bmask: np.ndarray
    ) -> np.ndarray:
        with torch.inference_mode():
            t_pc = torch.from_numpy(pc).to(device, non_blocking=True)
            t_ps = torch.from_numpy(ps).to(device, non_blocking=True)
            t_pg = torch.from_numpy(pg).to(device, non_blocking=True)
            t_pcl = torch.from_numpy(pcl).to(device, non_blocking=True)
            t_bm = torch.from_numpy(bmask > 0).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    bid_l = p_net.forward_bid(t_pc, t_ps, t_pg, t_pcl)
            else:
                bid_l = p_net.forward_bid(t_pc, t_ps, t_pg, t_pcl)
            return bid_l.float().masked_fill(~t_bm, -1e9).cpu().numpy()

    return eval_v, eval_p, eval_pass, eval_bid
