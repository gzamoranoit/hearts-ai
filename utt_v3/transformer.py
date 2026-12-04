"""Asymmetric 61-Token Card-Transformer (V: d=128 L=4 + EMA; P: d=160 L=4 + Policy/Pass/Belief).

Exact 4! * (13!)^4 suit- and rank-power-permutation invariance:
  Tokens (61 total):
    - [0..51]  : 52 Card tokens
    - [52..55] : 4 Suit tokens
    - [56..59] : 4 Structured Clause/Contract tokens (inactive clauses masked out of attention!)
    - [60]     : 1 Global/Rule token

  10 Relative Attention Bias Relations (learned per head, zero raw suit/rank IDs):
    0: default (cross-suit / unrelated)
    1: self (i == j)
    2: same suit, card i has strictly HIGHER card_power than card j
    3: same suit, card i has strictly LOWER  card_power than card j
    4: card -> its own suit token
    5: suit -> its own 13 card tokens
    6: card <-> global token
    7: suit <-> global token
    8: card <-> clause token (when card belongs to clause k's bitmask!)
    9: clause <-> global token
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utt_v3.c_backend import (
    UTT3_CL_DIM,
    UTT3_MAX_CLAUSES,
    UTT3_PC_DIM,
    UTT3_PG_DIM,
    UTT3_PS_DIM,
    UTT3_VC_DIM,
    UTT3_VG_DIM,
    UTT3_VS_DIM,
)

NUM_TOKENS = 61  # 52 cards + 4 suits + 4 clauses + 1 global
NUM_RELATIONS = 10


@dataclass
class UTT3BackboneConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ffn_dim: int = 256
    dropout: float = 0.12


DEFAULT_V_CFG = UTT3BackboneConfig(d_model=128, n_heads=4, n_layers=4, ffn_dim=256, dropout=0.15)
DEFAULT_P_CFG = UTT3BackboneConfig(d_model=160, n_heads=4, n_layers=4, ffn_dim=320, dropout=0.10)


class _RelAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = float(dropout)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(dropout)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, NUM_RELATIONS))

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,              # (B, 61, D)
        base_onehot: torch.Tensor,    # (10, 3721) float static relation matrix
        dyn_masks_flat: torch.Tensor, # (B, 3, 3721) float dynamic [higher, lower, card<->clause]
        key_mask_bias: torch.Tensor,  # (B, 1, 1, 61) float (0.0 or -1e4/-1e9)
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 100% ZERO-ATOMIC relative attention bias (eliminates CUDA index_backward atomicAdd stalls!):
        #   base  : (1, H, 61, 61) via tiny (H, 10) @ (10, 3721) GEMM
        #   delta : (B, H, 61, 61) via batched (1, H, 3) @ (B, 3, 3721) GEMM
        rb = self.rel_bias.to(dtype=q.dtype)
        base = torch.matmul(rb, base_onehot.to(dtype=q.dtype)).view(1, self.n_heads, T, T)
        dd = torch.stack([rb[:, 2] - rb[:, 0], rb[:, 3] - rb[:, 0], rb[:, 8] - rb[:, 0]], dim=1)  # (H, 3)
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


class UTT3CardTransformerBackbone(nn.Module):
    """61-token suit- and rank-power-equivariant Card-Transformer backbone."""

    def __init__(self, card_dim: int, suit_dim: int, glob_dim: int, clause_dim: int, cfg: UTT3BackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.card_proj = nn.Sequential(nn.Linear(card_dim, d), nn.GELU(), nn.Linear(d, d))
        self.suit_proj = nn.Sequential(nn.Linear(suit_dim, d), nn.GELU(), nn.Linear(d, d))
        self.clause_proj = nn.Sequential(nn.Linear(clause_dim, d), nn.GELU(), nn.Linear(d, d))
        self.glob_proj = nn.Sequential(nn.Linear(glob_dim, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(4, d) * 0.02)  # 0=card, 1=suit, 2=clause, 3=global

        self.blocks = nn.ModuleList(
            [_RelAttnBlock(d, cfg.n_heads, cfg.ffn_dim, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.ln_out = nn.LayerNorm(d)

        # Precompute static structural part of the 61x61 relation matrix (zero raw suit/rank IDs!)
        base = torch.zeros((NUM_TOKENS, NUM_TOKENS), dtype=torch.long)
        for i in range(NUM_TOKENS):
            base[i, i] = 1
        for c in range(52):
            su = c // 13
            base[c, 52 + su] = 4
            base[52 + su, c] = 5
            base[c, 60] = 6
            base[60, c] = 6
        for su in range(4):
            base[52 + su, 60] = 7
            base[60, 52 + su] = 7
        for cl in range(UTT3_MAX_CLAUSES):
            base[56 + cl, 60] = 9
            base[60, 56 + cl] = 9

        same_suit = torch.zeros((52, 52), dtype=torch.bool)
        for su in range(4):
            s0, s1 = su * 13, (su + 1) * 13
            same_suit[s0:s1, s0:s1] = True
        same_suit.fill_diagonal_(False)

        base_oh = F.one_hot(base.view(-1), num_classes=NUM_RELATIONS).transpose(0, 1).contiguous().float()  # (10, 3721)
        self.register_buffer("_base_onehot", base_oh, persistent=False)
        self.register_buffer("_same_suit", same_suit, persistent=False)

    def _build_dyn_masks(
        self, xc: torch.Tensor, xcl: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = xc.shape[0]
        dev = xc.device
        dyn = torch.zeros((B, 3, NUM_TOKENS, NUM_TOKENS), dtype=dtype, device=dev)

        # Dynamic same-suit card-power comparisons (invariant under all (13!)^4 power perms!)
        pw = torch.round(xc[:, :, 0] * 12.0).to(torch.int16)  # (B, 52)
        same_s = self._same_suit.unsqueeze(0)
        dyn[:, 0, :52, :52] = ((pw.unsqueeze(2) > pw.unsqueeze(1)) & same_s).to(dtype=dtype)
        dyn[:, 1, :52, :52] = ((pw.unsqueeze(2) < pw.unsqueeze(1)) & same_s).to(dtype=dtype)

        # Dynamic card <-> clause membership links (read from last 4 cols of xc!)
        cl_active = xcl[:, :, 0] < 0.5  # (B, 4): True when clause type != CLAUSE_NONE
        in_cl = ((xc[:, :, -4:] > 0.5) & cl_active.unsqueeze(1)).to(dtype=dtype)  # (B, 52, 4)
        dyn[:, 2, :52, 56:60] = in_cl
        dyn[:, 2, 56:60, :52] = in_cl.transpose(1, 2)

        mask_val = -1e4 if dtype == torch.float16 else -1e9
        km_bias = torch.zeros((B, 1, 1, NUM_TOKENS), dtype=dtype, device=dev)
        km_bias[:, 0, 0, 56:60] = (~cl_active).to(dtype=dtype) * mask_val
        return dyn.view(B, 3, NUM_TOKENS * NUM_TOKENS), km_bias

    def forward(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> torch.Tensor:
        c_t = self.card_proj(xc) + self.type_emb[0]
        s_t = self.suit_proj(xs) + self.type_emb[1]
        cl_t = self.clause_proj(xcl) + self.type_emb[2]
        g_t = self.glob_proj(xg).unsqueeze(1) + self.type_emb[3]

        x = torch.cat([c_t, s_t, cl_t, g_t], dim=1)  # (B, 61, D)
        dyn_masks_flat, km_bias = self._build_dyn_masks(xc, xcl, x.dtype)
        for blk in self.blocks:
            x = blk(x, self._base_onehot, dyn_masks_flat, km_bias)
        return self.ln_out(x)


class UTT3TransformerV(nn.Module):
    """Omniscient Value Card-Transformer (Default: d=128, L=4, dropout=0.15, ~730k params)."""

    def __init__(self, cfg: UTT3BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DEFAULT_V_CFG
        d = self.cfg.d_model
        self.backbone = UTT3CardTransformerBackbone(UTT3_VC_DIM, UTT3_VS_DIM, UTT3_VG_DIM, UTT3_CL_DIM, self.cfg)
        self.val_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 4),
        )
        self.aux_tricks = nn.Linear(d * 3, 4)
        self.aux_moon = nn.Linear(d * 3, 1)

    def forward(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        toks = self.backbone(xc, xs, xg, xcl)  # (B, 61, D)
        s_mean = toks[:, 52:56, :].mean(dim=1)
        cl_active = (xcl[:, :, 0] < 0.5).to(dtype=toks.dtype).unsqueeze(-1)  # (B, 4, 1)
        cl_sum = (toks[:, 56:60, :] * cl_active).sum(dim=1)
        cl_cnt = cl_active.sum(dim=1).clamp(min=1.0)
        cl_mean = cl_sum / cl_cnt
        g_tok = toks[:, 60, :]

        h = torch.cat([g_tok, s_mean, cl_mean], dim=-1)  # (B, 3D)
        val = self.val_head(h)
        aux_t = torch.sigmoid(self.aux_tricks(h))
        aux_m = self.aux_moon(h)
        return val, aux_t, aux_m


class UTT3TransformerP(nn.Module):
    """Multi-Task Policy + PassHead + BeliefHead Card-Transformer (Default: d=160, L=4, ~1.25M params)."""

    def __init__(self, cfg: UTT3BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DEFAULT_P_CFG
        d = self.cfg.d_model
        self.backbone = UTT3CardTransformerBackbone(UTT3_PC_DIM, UTT3_PS_DIM, UTT3_PG_DIM, UTT3_CL_DIM, self.cfg)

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
        self.belief_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 4),  # [rel+1, rel+2, rel+3, undealt]
        )

    def _card_features(self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor) -> torch.Tensor:
        bsz = xc.shape[0]
        toks = self.backbone(xc, xs, xg, xcl)  # (B, 61, D)
        c_tok = toks[:, :52, :]
        s_tok = toks[:, 52:56, :]
        g_tok = toks[:, 60, :]
        s_exp = s_tok.unsqueeze(2).expand(bsz, 4, 13, -1).reshape(bsz, 52, -1)
        g_exp = g_tok.unsqueeze(1).expand(bsz, 52, -1)
        return torch.cat([c_tok, s_exp, g_exp], dim=-1)  # (B, 52, 3D)

    def forward(
        self, xc: torch.Tensor, xs: torch.Tensor, xg: torch.Tensor, xcl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self._card_features(xc, xs, xg, xcl)
        act_logits = self.act_head(f).squeeze(-1)   # (B, 52)
        pass_logits = self.pass_head(f).squeeze(-1) # (B, 52)
        belief_logits = self.belief_head(f)         # (B, 52, 4)
        return act_logits, pass_logits, belief_logits


class ModelEMA:
    """Exponential Moving Average tracker for anti-drift V weights."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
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


def save_utt3_ckpt(
    path: str | Path,
    v_net: UTT3TransformerV,
    p_net: UTT3TransformerP,
    v_ema: ModelEMA | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vm = v_net._orig_mod if hasattr(v_net, "_orig_mod") else v_net
    pm = p_net._orig_mod if hasattr(p_net, "_orig_mod") else p_net
    payload: dict[str, Any] = {
        "arch": "utt_v3_asymmetric_transformer",
        "v_cfg": asdict(vm.cfg),
        "p_cfg": asdict(pm.cfg),
        "v_state_dict": {k: v.detach().cpu() for k, v in vm.state_dict().items()},
        "p_state_dict": {k: v.detach().cpu() for k, v in pm.state_dict().items()},
    }
    if v_ema is not None:
        payload["v_ema_state_dict"] = {k: v.detach().cpu() for k, v in v_ema.ema.state_dict().items()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_utt3_ckpt(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    use_ema: bool = True,
) -> tuple[UTT3TransformerV, UTT3TransformerP, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    v_cfg = UTT3BackboneConfig(**ckpt["v_cfg"])
    p_cfg = UTT3BackboneConfig(**ckpt["p_cfg"])
    v_net = UTT3TransformerV(v_cfg)
    p_net = UTT3TransformerP(p_cfg)
    v_sd = ckpt["v_ema_state_dict"] if (use_ema and "v_ema_state_dict" in ckpt) else ckpt["v_state_dict"]
    v_net.load_state_dict(v_sd)
    p_net.load_state_dict(ckpt["p_state_dict"])
    v_net.to(device).eval()
    p_net.to(device).eval()
    return v_net, p_net, ckpt


def make_gpu_eval_fns_v3(
    v_net: UTT3TransformerV,
    p_net: UTT3TransformerP,
    device: torch.device,
    *,
    use_amp: bool = True,
    return_belief: bool = True,
):
    """Build fast batched GPU evaluators `(eval_v, eval_p, eval_pass)` for UTT v3."""
    dev_type = device.type
    if dev_type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif dev_type == "mps":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.bfloat16
        use_amp = False

    def eval_v(vc: np.ndarray, vs: np.ndarray, vg: np.ndarray, vcl: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            t_vc = torch.from_numpy(vc).to(device, non_blocking=True)
            t_vs = torch.from_numpy(vs).to(device, non_blocking=True)
            t_vg = torch.from_numpy(vg).to(device, non_blocking=True)
            t_vcl = torch.from_numpy(vcl).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    val, _, _ = v_net(t_vc, t_vs, t_vg, t_vcl)
            else:
                val, _, _ = v_net(t_vc, t_vs, t_vg, t_vcl)
            return val.float().clamp(-1.0, 1.0).cpu().numpy()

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
                    act_l, _, bel_l = p_net(t_pc, t_ps, t_pg, t_pcl)
            else:
                act_l, _, bel_l = p_net(t_pc, t_ps, t_pg, t_pcl)
            act_l = act_l.float().masked_fill(~t_pm, -1e9)
            probs = torch.softmax(act_l, dim=-1).cpu().numpy()
            if not return_belief:
                return probs, None
            # Mask inactive opponent seats & undealt slot cleanly using pg[45..47] & pg[49]
            bel_l = bel_l.float()
            seat_ok = t_pg[:, 45:48] > 0.5  # (B, 3) active rel+1, rel+2, rel+3
            stub_ok = t_pg[:, 49:50] > 1e-6 # (B, 1) undealt cards exist
            cls_ok = torch.cat([seat_ok, stub_ok], dim=-1)  # (B, 4)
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
                    _, pass_l, _ = p_net(t_pc, t_ps, t_pg, t_pcl)
            else:
                _, pass_l, _ = p_net(t_pc, t_ps, t_pg, t_pcl)
            return pass_l.float().masked_fill(~t_hm, -1e9).cpu().numpy()

    return eval_v, eval_p, eval_pass
