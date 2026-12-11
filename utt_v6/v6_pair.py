"""UTT v6 Paired Foundation Models: 14.12M Transformer V + 10.2M Transformer P + Checkpoint & GPU Inference Helpers.

Both V and P share:
  - Strict 4! * (13!)^4 suit- and rank-power-equivariance
  - 11-relation dynamic card-graph attention (including Relation #10: Same-Past-Trick!)
  - SwiGLU FFNs + Fused QK-Norm
  - Drop-in compatibility with VecUTT6SelfPlayPool, VecUTT4PuctBatch, plan_pass_v4_gpu, and plan_bid_v4_gpu!
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utt_v4.c_backend import UTT4_MAX_BIDS
from utt_v4.transformer import ModelEMA, UTT4BackboneConfig, count_parameters
from utt_v6.archs import TransformerVContender
from utt_v6.model import UTT6CardTransformerBackbone

# Bake-off winner V (14.12M params, exact shape of utt_v6_bakeoff_scaled_14m_tf.pt!)
DEFAULT_V6_V_CFG = UTT4BackboneConfig(
    d_model=384, n_heads=8, n_layers=8, ffn_dim=768, dropout=0.10, qk_norm=True
)
# Scaled 8-layer P (~10.2M params, 1.85x P1_R09's P, full 8-hop depth + Same-Past-Trick!)
DEFAULT_V6_P_CFG = UTT4BackboneConfig(
    d_model=320, n_heads=8, n_layers=8, ffn_dim=640, dropout=0.08, qk_norm=True
)


class UTT6TransformerP(nn.Module):
    """Multi-Task Policy + PassHead + BidHead + BeliefHead 11-Relation Card-Transformer (Default: d=320, L=8, ~10.2M)."""

    def __init__(self, cfg: UTT4BackboneConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DEFAULT_V6_P_CFG
        d = self.cfg.d_model
        self.backbone = UTT6CardTransformerBackbone(self.cfg)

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
        f_card = torch.cat([c_tok, s_exp, g_exp], dim=-1)
        f_glob = torch.cat([g_tok, s_tok.mean(dim=1), cl_tok.mean(dim=1)], dim=-1)

        act_logits = self.act_head(f_card).squeeze(-1)
        pass_logits = self.pass_head(f_card).squeeze(-1)
        bid_logits = self.bid_head(f_glob)
        belief_logits = self.belief_head(f_card)
        return act_logits, pass_logits, bid_logits, belief_logits


def save_utt6_ckpt(
    path: str | Path,
    v_net: TransformerVContender,
    p_net: UTT6TransformerP,
    v_ema: ModelEMA | None = None,
    p_ema: ModelEMA | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v_src = v_net._orig_mod if hasattr(v_net, "_orig_mod") else v_net
    p_src = p_net._orig_mod if hasattr(p_net, "_orig_mod") else p_net
    payload: dict[str, Any] = {
        "version": "utt_v6_pair",
        "v_cfg": asdict(v_src.cfg),
        "p_cfg": asdict(p_src.cfg),
        "v_state_dict": v_src.state_dict(),
        "p_state_dict": p_src.state_dict(),
    }
    if v_ema is not None:
        payload["v_ema_state_dict"] = v_ema.ema.state_dict()
        payload["v_ema_updates"] = int(v_ema.num_updates)
    if p_ema is not None:
        payload["p_ema_state_dict"] = p_ema.ema.state_dict()
        payload["p_ema_updates"] = int(p_ema.num_updates)
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_utt6_ckpt(
    path: str | Path,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[TransformerVContender, UTT6TransformerP, dict[str, Any]]:
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    v_cfg = UTT4BackboneConfig(**ck["v_cfg"])
    p_cfg = UTT4BackboneConfig(**ck["p_cfg"])
    v_net = TransformerVContender(v_cfg)
    p_net = UTT6TransformerP(p_cfg)
    v_sd = ck["v_ema_state_dict"] if (use_ema and "v_ema_state_dict" in ck) else ck["v_state_dict"]
    p_sd = ck["p_ema_state_dict"] if (use_ema and "p_ema_state_dict" in ck) else ck["p_state_dict"]
    v_net.load_state_dict(v_sd)
    p_net.load_state_dict(p_sd)
    dev = torch.device(device)
    v_net.to(dev).eval()
    p_net.to(dev).eval()
    return v_net, p_net, ck


def make_gpu_eval_fns_v6(
    v_net: TransformerVContender,
    p_net: UTT6TransformerP,
    device: str | torch.device,
    *,
    use_amp: bool = True,
    return_belief: bool = True,
    max_chunk: int = 2048,
    compile_cuda: bool = False,
):
    """Drop-in fast GPU batched inference wrappers for VecUTT6SelfPlayPool & VecUTT4PuctBatch."""
    dev = torch.device(device)
    v_net.to(dev).eval()
    p_net.to(dev).eval()
    amp_ok = use_amp and (dev.type in ("cuda", "mps"))
    amp_dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    v_infer = v_net.forward_value_only
    p_play_infer = p_net.forward_play
    if compile_cuda and dev.type == "cuda":
        v_infer = torch.compile(v_net.forward_value_only, dynamic=True)
        p_play_infer = torch.compile(p_net.forward_play, dynamic=True)

    @torch.inference_mode()
    def eval_v_fn(vc: np.ndarray, vs: np.ndarray, vg: np.ndarray, vcl: np.ndarray) -> np.ndarray:
        n = vc.shape[0]
        out = np.empty((n, 4), dtype=np.float32)
        for s in range(0, n, max_chunk):
            e = min(n, s + max_chunk)
            tc = torch.from_numpy(vc[s:e]).to(dev, non_blocking=True)
            ts = torch.from_numpy(vs[s:e]).to(dev, non_blocking=True)
            tg = torch.from_numpy(vg[s:e]).to(dev, non_blocking=True)
            tcl = torch.from_numpy(vcl[s:e]).to(dev, non_blocking=True)
            if amp_ok:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    v_exp = v_infer(tc, ts, tg, tcl)
            else:
                v_exp = v_infer(tc, ts, tg, tcl)
            out[s:e] = v_exp.float().clamp(-1.0, 1.0).cpu().numpy()
        return out

    @torch.inference_mode()
    def eval_p_fn(
        pc: np.ndarray, ps: np.ndarray, pg: np.ndarray, pcl: np.ndarray, pm: np.ndarray
    ):
        n = pc.shape[0]
        probs_out = np.empty((n, 52), dtype=np.float32)
        bel_out = np.empty((n, 52, 4), dtype=np.float32) if return_belief else None
        for s in range(0, n, max_chunk):
            e = min(n, s + max_chunk)
            tc = torch.from_numpy(pc[s:e]).to(dev, non_blocking=True)
            ts = torch.from_numpy(ps[s:e]).to(dev, non_blocking=True)
            tg = torch.from_numpy(pg[s:e]).to(dev, non_blocking=True)
            tcl = torch.from_numpy(pcl[s:e]).to(dev, non_blocking=True)
            tm = torch.from_numpy(pm[s:e] > 0).to(dev, non_blocking=True)
            if amp_ok:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    act_l, bel_l = p_play_infer(tc, ts, tg, tcl, need_belief=return_belief)
            else:
                act_l, bel_l = p_play_infer(tc, ts, tg, tcl, need_belief=return_belief)
            act_l = act_l.float().masked_fill(~tm, -1e9)
            probs_out[s:e] = F.softmax(act_l, dim=-1).cpu().numpy()
            if return_belief and bel_l is not None and bel_out is not None:
                bel_out[s:e] = F.softmax(bel_l.float(), dim=-1).cpu().numpy()
        return (probs_out, bel_out) if return_belief else probs_out

    @torch.inference_mode()
    def eval_pass_fn(
        pc: np.ndarray, ps: np.ndarray, pg: np.ndarray, pcl: np.ndarray, hm: np.ndarray | None = None
    ) -> np.ndarray:
        n = pc.shape[0]
        out = np.empty((n, 52), dtype=np.float32)
        for s in range(0, n, max_chunk):
            e = min(n, s + max_chunk)
            tc = torch.from_numpy(pc[s:e]).to(dev, non_blocking=True)
            ts = torch.from_numpy(ps[s:e]).to(dev, non_blocking=True)
            tg = torch.from_numpy(pg[s:e]).to(dev, non_blocking=True)
            tcl = torch.from_numpy(pcl[s:e]).to(dev, non_blocking=True)
            if amp_ok:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    pl = p_net.forward_pass(tc, ts, tg, tcl)
            else:
                pl = p_net.forward_pass(tc, ts, tg, tcl)
            pl_f = pl.float()
            if hm is not None:
                m = torch.from_numpy(hm[s:e] > 0).to(dev, non_blocking=True)
                pl_f = pl_f.masked_fill(~m, -1e9)
            out[s:e] = pl_f.cpu().numpy()
        return out

    @torch.inference_mode()
    def eval_bid_fn(
        pc: np.ndarray, ps: np.ndarray, pg: np.ndarray, pcl: np.ndarray, bmask: np.ndarray | None = None
    ) -> np.ndarray:
        n = pc.shape[0]
        out = np.empty((n, 14), dtype=np.float32)
        for s in range(0, n, max_chunk):
            e = min(n, s + max_chunk)
            tc = torch.from_numpy(pc[s:e]).to(dev, non_blocking=True)
            ts = torch.from_numpy(ps[s:e]).to(dev, non_blocking=True)
            tg = torch.from_numpy(pg[s:e]).to(dev, non_blocking=True)
            tcl = torch.from_numpy(pcl[s:e]).to(dev, non_blocking=True)
            if amp_ok:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    bl = p_net.forward_bid(tc, ts, tg, tcl)
            else:
                bl = p_net.forward_bid(tc, ts, tg, tcl)
            bl_f = bl.float()
            if bmask is not None:
                bm = torch.from_numpy(bmask[s:e] > 0).to(dev, non_blocking=True)
                bl_f = bl_f.masked_fill(~bm, -1e9)
            out[s:e] = bl_f.cpu().numpy()
        return out

    return eval_v_fn, eval_p_fn, eval_pass_fn, eval_bid_fn
