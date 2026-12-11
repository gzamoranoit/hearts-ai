"""Clean LoRA Cartridge System for UTT v6 (14.12M Transformer V + 9.90M Transformer P).

Key properties:
  - Exact step-0 identity: lora_B is zero-initialized, so LoRALinear(x) == base(x) bit-for-bit at init!
  - Zero inference overhead: `export_merged_state_dict()` / `sync_ema_to_merged()` folds
    `W_eff = W_base + (alpha / rank) * (B @ A)` directly back into plain `nn.Linear` weights so
    torch.compile, self-play, and all benchmark scripts run at 100% native R16 speed!
  - Tiny modular cartridges (~10-14 MB): saves ONLY trainable LoRA + head weights, leaving the
    24M universal base checkpoint (e.g. utt_v6_r16.pt) completely untouched and read-only.
  - Supports `--lora-rank 0` to seamlessly toggle full fine-tuning with the exact same trainer.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from utt_v4.transformer import ModelEMA, UTT4BackboneConfig, count_parameters
from utt_v6.archs import TransformerVContender
from utt_v6.v6_pair import (
    DEFAULT_V6_P_CFG,
    DEFAULT_V6_V_CFG,
    UTT6TransformerP,
    load_utt6_ckpt,
)


class LoRALinear(nn.Module):
    """Drop-in frozen-base + low-rank trainable adapter wrapping an existing nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0, dropout: float = 0.05) -> None:
        super().__init__()
        assert rank > 0
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        h = self.drop(x)
        delta = F.linear(F.linear(h, self.lora_A.to(dtype=h.dtype)), self.lora_B.to(dtype=h.dtype))
        return base_out + delta * self.scale

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        w = self.base.weight.detach().float()
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scale
        return (w + delta).to(dtype=self.base.weight.dtype)


def _replace_linears_with_lora(module: nn.Module, rank: int, alpha: float, dropout: float) -> int:
    replaced = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            continue
        if isinstance(child, nn.Linear):
            setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
        else:
            replaced += _replace_linears_with_lora(child, rank, alpha, dropout)
    return replaced


def inject_lora_v6(
    model: nn.Module,
    *,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    unfreeze_heads: bool = True,
    unfreeze_rel_bias: bool = True,
) -> dict[str, int]:
    """Attach LoRA adapters to all Transformer blocks (or leave all params trainable if rank == 0)."""
    if rank <= 0:
        for p in model.parameters():
            p.requires_grad_(True)
        tot = count_parameters(model)
        return {"replaced": 0, "trainable": tot, "total": tot}

    # 1. Freeze everything in the base model first
    for p in model.parameters():
        p.requires_grad_(False)

    # 2. Wrap every Linear inside backbone.blocks (attention qkv/proj + SwiGLU FFN)
    blocks = model.backbone.blocks
    n_rep = _replace_linears_with_lora(blocks, rank=rank, alpha=alpha, dropout=dropout)

    # 3. Unfreeze tiny relative-attention edge biases (88 params/layer) so graph attention adapts cleanly
    if unfreeze_rel_bias:
        for name, p in model.backbone.named_parameters():
            if name.endswith("rel_bias") or name.startswith("ln_out."):
                p.requires_grad_(True)

    # 4. Unfreeze task readout heads (val/trick/clause/moon on V; act/pass/bid/belief on P)
    if unfreeze_heads:
        head_prefixes = (
            "val_head.", "trick_head.", "clause_head.", "aux_moon.",
            "act_head.", "pass_head.", "bid_head.", "belief_head.",
        )
        for name, p in model.named_parameters():
            if name.startswith(head_prefixes):
                p.requires_grad_(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"replaced": n_rep, "trainable": trainable, "total": total}


@torch.no_grad()
def export_merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Fold every LoRALinear into a plain nn.Linear state_dict matching the original base architecture!"""
    raw = model.state_dict()
    lora_prefixes: dict[str, LoRALinear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            lora_prefixes[name] = mod

    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        matched = False
        for pref, mod in lora_prefixes.items():
            if k == f"{pref}.base.weight":
                out[f"{pref}.weight"] = mod.merged_weight().detach().clone()
                matched = True
                break
            if k == f"{pref}.base.bias":
                out[f"{pref}.bias"] = v.detach().clone()
                matched = True
                break
            if k.startswith(f"{pref}.lora_"):
                matched = True
                break
        if not matched:
            out[k] = v.detach().clone()
    return out


@torch.no_grad()
def sync_lora_to_plain_model(src_lora: nn.Module, dst_plain: nn.Module) -> None:
    """Fast in-place merge of a LoRA-wrapped model (or its EMA) into a plain un-wrapped inference model."""
    merged = export_merged_state_dict(src_lora)
    dst_plain.load_state_dict(merged, strict=True)


def extract_trainable_state_dict(model: nn.Module, ref_model: nn.Module | None = None) -> dict[str, torch.Tensor]:
    """Extract ONLY trainable parameters (LoRA A/B + unfrozen heads) for tiny ~10 MB cartridge saves."""
    src = model if ref_model is None else ref_model
    trainable_names = {n for n, p in src.named_parameters() if p.requires_grad}
    sd = model.state_dict()
    return {k: v.detach().cpu().clone() for k, v in sd.items() if k in trainable_names}


def save_lora_cartridge(
    path: str | Path,
    v_net: nn.Module,
    p_net: nn.Module,
    v_ema: ModelEMA | None,
    p_ema: ModelEMA | None,
    *,
    lora_cfg: dict[str, Any],
    base_ckpt_name: str,
    extra: dict[str, Any] | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "utt_v6_lora_cartridge",
        "base_ckpt": str(base_ckpt_name),
        "lora_cfg": dict(lora_cfg),
        "v_adapter": extract_trainable_state_dict(v_net, v_net),
        "p_adapter": extract_trainable_state_dict(p_net, p_net),
    }
    if v_ema is not None:
        payload["v_ema_adapter"] = extract_trainable_state_dict(v_ema.ema, v_net)
        payload["v_ema_updates"] = int(v_ema.num_updates)
    if p_ema is not None:
        payload["p_ema_adapter"] = extract_trainable_state_dict(p_ema.ema, p_net)
        payload["p_ema_updates"] = int(p_ema.num_updates)
    if extra:
        payload.update(extra)
    tmp = p.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def load_utt6_with_lora(
    base_ckpt_path: str | Path,
    lora_ckpt_path: str | Path,
    device: str | torch.device = "cpu",
    *,
    use_ema: bool = True,
    merge: bool = True,
) -> tuple[TransformerVContender, UTT6TransformerP, dict[str, Any]]:
    """Load base UTT v6 checkpoint + LoRA cartridge and optionally merge into plain zero-overhead models!"""
    dev = torch.device(device)
    v_net, p_net, base_meta = load_utt6_ckpt(base_ckpt_path, device=dev, use_ema=True)
    lck = torch.load(lora_ckpt_path, map_location="cpu", weights_only=False)
    lcfg = dict(lck["lora_cfg"])

    inject_lora_v6(
        v_net,
        rank=int(lcfg.get("rank", 32)),
        alpha=float(lcfg.get("alpha", 64.0)),
        dropout=0.0,
        unfreeze_heads=bool(lcfg.get("unfreeze_heads", True)),
        unfreeze_rel_bias=bool(lcfg.get("unfreeze_rel_bias", True)),
    )
    inject_lora_v6(
        p_net,
        rank=int(lcfg.get("rank", 32)),
        alpha=float(lcfg.get("alpha", 64.0)),
        dropout=0.0,
        unfreeze_heads=bool(lcfg.get("unfreeze_heads", True)),
        unfreeze_rel_bias=bool(lcfg.get("unfreeze_rel_bias", True)),
    )

    v_key = "v_ema_adapter" if (use_ema and "v_ema_adapter" in lck) else "v_adapter"
    p_key = "p_ema_adapter" if (use_ema and "p_ema_adapter" in lck) else "p_adapter"
    v_net.load_state_dict(lck[v_key], strict=False)
    p_net.load_state_dict(lck[p_key], strict=False)
    v_net.to(dev).eval()
    p_net.to(dev).eval()

    if not merge:
        return v_net, p_net, lck

    # Merge into plain un-wrapped TransformerVContender & UTT6TransformerP (zero inference overhead!)
    v_cfg = UTT4BackboneConfig(**base_meta.get("v_cfg", {})) if base_meta.get("v_cfg") else DEFAULT_V6_V_CFG
    p_cfg = UTT4BackboneConfig(**base_meta.get("p_cfg", {})) if base_meta.get("p_cfg") else DEFAULT_V6_P_CFG
    v_plain = TransformerVContender(v_cfg).to(dev)
    p_plain = UTT6TransformerP(p_cfg).to(dev)
    sync_lora_to_plain_model(v_net, v_plain)
    sync_lora_to_plain_model(p_net, p_plain)
    v_plain.eval()
    p_plain.eval()
    return v_plain, p_plain, lck
