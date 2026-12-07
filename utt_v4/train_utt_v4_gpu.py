"""UTT v4 GPU Self-Play Trainer (Colab Pro L4 / A100 / Apple Silicon MPS).

Key Phase 4 Upgrades (validated in pre-flight bake-off):
  - Chronological Card-Reading Features (+5 dims/card, 0 extra tokens)
  - Distributional HL-Gauss (21 bins) + Exact 0..13 Trick-Count CE + 4x4 Clause-Trigger BCE on V
  - Scaled Asymmetric SwiGLU + Fused QK-Norm Transformers:
      V: d=192, L=6, h=6, ffn=512 (~3.2M params) + ModelEMA (0.9995)
      P: d=256, L=6, h=8, ffn=688 (~5.5M params, Policy + PassHead + BidHead + BeliefHead) + ModelEMA (0.999)
  - Two-Phase Progressive Search Ramp (B=1024 continuous-refill pool):
      Phase A (R01..R15): 10,000 hands/rd, full_iters=200, fast_iters=48, pure z (alpha_q=0.0)
      Phase B (R16..R50):  8,000 hands/rd, full_iters=400, fast_iters=64, KataGo Q_root blending (alpha_q=0.35)
  - Rebalanced 70% Structured + 30% Wild Visual-Designer Curriculum (0.0% holdout leakage)
  - 4 Strictly Read-Only Zero-Shot Probes every round: ZS-HEARTS, ZS-SP2v2, ZS-OHHELL, ZS-COMBO-PLAYONLY
  - Auto-Resume + Single-Repo GitHub Draft Release Sync + R15 Canary Gate + --speed-check benchmark
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utt_v4.build_probes import replay_probe_v4
from utt_v4.c_backend import VecUTT4SelfPlayPool
from utt_v4.gh_release_sync import GitHubReleaseSync
from utt_v4.rules import (
    CUSTOM_COMBO_PARITY_V4,
    HEARTS_V4,
    OH_HELL_H7_V4,
    SPADES_2V2_V4,
    sample_training_rules_v4,
)
from utt_v4.transformer import (
    DEFAULT_P_CFG,
    DEFAULT_V_CFG,
    HL_SIGMA,
    ModelEMA,
    UTT4BackboneConfig,
    UTT4TransformerP,
    UTT4TransformerV,
    count_parameters,
    hl_gauss_target,
    make_gpu_eval_fns_v4,
    save_utt4_ckpt,
)


def _r0_rollout_worker(args_tuple: tuple) -> dict[str, np.ndarray]:
    nh, full_it, fast_it, full_p, c_puct, fpu, dir_eps, pass_cands, eg_left, seed = args_tuple
    rng = np.random.default_rng(seed)
    rules_list = [sample_training_rules_v4(rng) for _ in range(nh)]
    pool = VecUTT4SelfPlayPool(
        batch_size=min(64, nh),
        full_iters=full_it,
        fast_iters=fast_it,
        full_prob=full_p,
        c_puct=c_puct,
        fpu_reduction=fpu,
        dirichlet_eps=dir_eps,
        pass_cands=pass_cands,
        endgame_tricks_left=eg_left,
        use_belief=False,
        seed=seed ^ 0x55555555,
    )
    try:
        res = pool.generate_round(rules_list, None, None)
    finally:
        pool.close()
    keep = (
        "vc", "vs", "vg", "vcl", "vy", "vmask", "vaux", "vq", "vq_valid",
        "pc", "ps", "pg", "pcl", "pm", "ppi", "pbel",
        "pass_pc", "pass_ps", "pass_pg", "pass_pcl", "pass_hm", "pass_tgt",
        "bid_pc", "bid_ps", "bid_pg", "bid_pcl", "bid_mask", "bid_tgt",
    )
    return {k: res[k] for k in keep}


def generate_r0_rollout_bootstrap(
    total_hands: int,
    *,
    full_iters: int,
    fast_iters: int,
    full_prob: float,
    c_puct: float,
    fpu: float,
    dir_eps: float,
    pass_cands: int,
    eg_left: int,
    seed: int,
    n_workers: int,
) -> dict[str, np.ndarray | float | int]:
    """ThreadPoolExecutor C rollout bootstrap (100% GIL-free, avoids Linux CUDA+fork deadlocks)."""
    t0 = time.perf_counter()
    w = max(1, min(n_workers, total_hands // 64 if total_hands >= 64 else 1))
    base = total_hands // w
    rem = total_hands % w
    tasks = []
    for wi in range(w):
        nh = base + (1 if wi < rem else 0)
        tasks.append((nh, full_iters, fast_iters, full_prob, c_puct, fpu, dir_eps, pass_cands, eg_left, seed + wi * 10007))
    if w == 1:
        parts = [_r0_rollout_worker(tasks[0])]
    else:
        with ThreadPoolExecutor(max_workers=w) as ex:
            parts = list(ex.map(_r0_rollout_worker, tasks))
    out: dict[str, np.ndarray | float | int] = {}
    for k in parts[0]:
        out[k] = np.concatenate([p[k] for p in parts], axis=0)
    out["completed_hands"] = total_hands
    out["sec"] = time.perf_counter() - t0
    return out


def eval_zero_shot_probe_v4(
    v_net: UTT4TransformerV,
    p_net: UTT4TransformerP,
    probe: dict[str, np.ndarray],
    device: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    v_net.eval()
    p_net.eval()
    dev_type = device.type
    with torch.inference_mode():
        v_preds = []
        n_v = len(probe["vc"])
        for s in range(0, n_v, 1024):
            e = min(n_v, s + 1024)
            t_vc = torch.from_numpy(probe["vc"][s:e]).to(device)
            t_vs = torch.from_numpy(probe["vs"][s:e]).to(device)
            t_vg = torch.from_numpy(probe["vg"][s:e]).to(device)
            t_vcl = torch.from_numpy(probe["vcl"][s:e]).to(device)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    v_exp, _, _, _, _ = v_net(t_vc, t_vs, t_vg, t_vcl)
            else:
                v_exp, _, _, _, _ = v_net(t_vc, t_vs, t_vg, t_vcl)
            v_preds.append(v_exp.float().clamp(-1.0, 1.0).cpu().numpy())
        vp = np.concatenate(v_preds, axis=0)
        vy = probe["vy"]
        vm = probe["vmask"] > 0.5
        v_mse = float(np.mean((vp[vm] - vy[vm]) ** 2))
        v_corr = float(np.corrcoef(vp[vm], vy[vm])[0, 1]) if np.std(vp[vm]) > 1e-8 else 0.0

        hits = 0
        tot = 0
        bel_hits = 0
        bel_tot = 0
        n_p = len(probe["pc"])
        for s in range(0, n_p, 1024):
            e = min(n_p, s + 1024)
            t_pc = torch.from_numpy(probe["pc"][s:e]).to(device)
            t_ps = torch.from_numpy(probe["ps"][s:e]).to(device)
            t_pg = torch.from_numpy(probe["pg"][s:e]).to(device)
            t_pcl = torch.from_numpy(probe["pcl"][s:e]).to(device)
            t_pm = torch.from_numpy(probe["pm"][s:e] > 0).to(device)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    act_l, _, _, bel_l = p_net(t_pc, t_ps, t_pg, t_pcl)
            else:
                act_l, _, _, bel_l = p_net(t_pc, t_ps, t_pg, t_pcl)
            act_l = act_l.float().masked_fill(~t_pm, -1e9)
            pred = act_l.argmax(dim=-1).cpu().numpy()
            pa = probe["pa"][s:e]
            hits += int(np.sum(pred == pa))
            tot += len(pa)

            bel_l = bel_l.float()
            seat_ok = t_pg[:, 45:48] > 0.5
            stub_ok = t_pg[:, 49:50] > 1e-6
            cls_ok = torch.cat([seat_ok, stub_ok], dim=-1)
            bel_pred = bel_l.masked_fill(~cls_ok.unsqueeze(1), -1e9).argmax(dim=-1).cpu().numpy()
            pb = probe["pbel"][s:e]
            vb = pb < 4
            if np.any(vb):
                bel_hits += int(np.sum(bel_pred[vb] == pb[vb]))
                bel_tot += int(np.sum(vb))

        out = {
            "v_mse": v_mse,
            "v_corr": v_corr,
            "p_top1": 100.0 * hits / max(1, tot),
            "bel_acc": 100.0 * bel_hits / max(1, bel_tot),
        }

        if "pass_pc" in probe and len(probe["pass_pc"]) > 0:
            t_pc = torch.from_numpy(probe["pass_pc"]).to(device)
            t_ps = torch.from_numpy(probe["pass_ps"]).to(device)
            t_pg = torch.from_numpy(probe["pass_pg"]).to(device)
            t_pcl = torch.from_numpy(probe["pass_pcl"]).to(device)
            t_hm = torch.from_numpy(probe["pass_hm"] > 0).to(device)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    _, pass_l, _, _ = p_net(t_pc, t_ps, t_pg, t_pcl)
            else:
                _, pass_l, _, _ = p_net(t_pc, t_ps, t_pg, t_pcl)
            pass_l = pass_l.float().masked_fill(~t_hm, -1e9)
            top3 = pass_l.topk(3, dim=-1).indices.cpu().numpy()
            tgt = probe["pass_tgt"]
            ov = 0
            for i in range(len(tgt)):
                true_set = set(np.flatnonzero(tgt[i] > 0).tolist())
                ov += len(true_set.intersection(top3[i].tolist()))
            out["pass_top3"] = 100.0 * ov / (3 * len(tgt))

        if "bid_pc" in probe and len(probe["bid_pc"]) > 0:
            t_pc = torch.from_numpy(probe["bid_pc"]).to(device)
            t_ps = torch.from_numpy(probe["bid_ps"]).to(device)
            t_pg = torch.from_numpy(probe["bid_pg"]).to(device)
            t_pcl = torch.from_numpy(probe["bid_pcl"]).to(device)
            t_bm = torch.from_numpy(probe["bid_mask"] > 0).to(device)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    bid_l = p_net.forward_bid(t_pc, t_ps, t_pg, t_pcl)
            else:
                bid_l = p_net.forward_bid(t_pc, t_ps, t_pg, t_pcl)
            bid_pred = bid_l.float().masked_fill(~t_bm, -1e9).argmax(dim=-1).cpu().numpy()
            btgt = probe["bid_tgt"]
            out["bid_acc"] = 100.0 * float(np.mean(bid_pred == btgt))
            out["bid_mae"] = float(np.mean(np.abs(bid_pred - btgt)))
        return out


def train_v_epoch(
    v_net: UTT4TransformerV,
    v_ema: ModelEMA,
    opt: torch.optim.Optimizer,
    v_buf: deque,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    alpha_q: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    seed: int,
) -> dict[str, float]:
    vc = np.concatenate([x[0] for x in v_buf], axis=0)
    vs = np.concatenate([x[1] for x in v_buf], axis=0)
    vg = np.concatenate([x[2] for x in v_buf], axis=0)
    vcl = np.concatenate([x[3] for x in v_buf], axis=0)
    vy = np.concatenate([x[4] for x in v_buf], axis=0)
    vm = np.concatenate([x[5] for x in v_buf], axis=0)
    va = np.concatenate([x[6] for x in v_buf], axis=0)
    vq = np.concatenate([x[7] for x in v_buf], axis=0)
    vqv = np.concatenate([x[8] for x in v_buf], axis=0)
    n = len(vc)
    if n < 32:
        return {"v_mse": 0.0, "v_ce": 0.0, "q_frac": 0.0}

    for g in opt.param_groups:
        g["lr"] = lr

    v_net.train()
    rng = np.random.default_rng(seed)
    dev_type = device.type
    cls_idx = torch.arange(14, device=device).view(1, 1, 14)
    bin_edges = v_net._orig_mod.bin_edges if hasattr(v_net, "_orig_mod") else v_net.bin_edges

    tot_mse = 0.0
    tot_ce = 0.0
    tot_steps = 0
    for ep in range(epochs):
        t_ep = time.perf_counter()
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 16:
                continue
            t_vc = torch.from_numpy(vc[idx]).to(device, dtype=torch.float32, non_blocking=True)
            t_vs = torch.from_numpy(vs[idx]).to(device, dtype=torch.float32, non_blocking=True)
            t_vg = torch.from_numpy(vg[idx]).to(device, dtype=torch.float32, non_blocking=True)
            t_vcl = torch.from_numpy(vcl[idx]).to(device, dtype=torch.float32, non_blocking=True)
            t_vy = torch.from_numpy(vy[idx]).to(device, non_blocking=True)
            t_vm = torch.from_numpy(vm[idx]).to(device, non_blocking=True)
            t_va = torch.from_numpy(va[idx]).to(device, non_blocking=True)
            t_vq = torch.from_numpy(vq[idx]).to(device, non_blocking=True)
            t_vqv = torch.from_numpy(vqv[idx]).to(device, non_blocking=True).unsqueeze(-1)

            # KataGo Q_root value target blending on full-search plies only!
            if alpha_q > 1e-6:
                w_q = alpha_q * t_vqv
                y_tgt = (1.0 - w_q) * t_vy + w_q * t_vq
            else:
                y_tgt = t_vy

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    v_exp, v_log, t_log, c_log, m_log = v_net(t_vc, t_vs, t_vg, t_vcl)
            else:
                v_exp, v_log, t_log, c_log, m_log = v_net(t_vc, t_vs, t_vg, t_vcl)

            v_log = v_log.float()
            t_log = t_log.float()
            c_log = c_log.float()
            m_log = m_log.float()
            v_exp = v_exp.float()

            # 1. Distributional HL-Gauss CE loss
            tgt_p = hl_gauss_target(y_tgt, bin_edges, sigma=HL_SIGMA)
            ce_v = -(tgt_p * F.log_softmax(v_log, dim=-1)).sum(dim=-1)
            loss_v = (ce_v * t_vm).sum() / t_vm.sum().clamp_min(1.0)

            # 2. Exact 0..13 trick-count distribution CE (masked to 0..hand_size)
            tw = t_va[:, :4].long().clamp(0, 13)
            hs = t_va[:, 5:6].long()
            t_log_m = t_log.masked_fill(cls_idx > hs.unsqueeze(-1), -1e9)
            ce_t = F.cross_entropy(t_log_m.reshape(-1, 14), tw.reshape(-1), reduction="none").view(-1, 4)
            loss_t = (ce_t * t_vm).sum() / t_vm.sum().clamp_min(1.0)

            # 3. 4x4 per-clause trigger BCE (only on active clauses & active seats)
            cl_act = t_va[:, 6:10].unsqueeze(1) * t_vm.unsqueeze(-1)
            cl_tgt = t_va[:, 10:26].view(-1, 4, 4)
            bce_c = F.binary_cross_entropy_with_logits(c_log, cl_tgt, reduction="none")
            loss_c = (bce_c * cl_act).sum() / cl_act.sum().clamp_min(1.0)

            # 4. Moon outcome aux BCE
            loss_m = F.binary_cross_entropy_with_logits(m_log.squeeze(-1), t_va[:, 4])

            loss = loss_v + 0.20 * loss_t + 0.20 * loss_c + 0.05 * loss_m

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(v_net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(v_net.parameters(), 1.0)
                opt.step()

            v_ema.update(v_net)

            with torch.no_grad():
                mse_b = (((v_exp - t_vy) ** 2) * t_vm).sum() / t_vm.sum().clamp_min(1.0)
            tot_mse += float(mse_b.item())
            tot_ce += float(loss_v.item())
            tot_steps += 1
        print(f"    [V ep {ep+1}/{epochs}] {n:,} rows in {time.perf_counter()-t_ep:.1f}s (lr={lr:.2e}, alpha_q={alpha_q:.2f})", flush=True)

    return {
        "v_mse": tot_mse / max(1, tot_steps),
        "v_ce": tot_ce / max(1, tot_steps),
        "q_frac": float(np.mean(vqv > 0.5)),
    }


def train_p_epoch(
    p_net: UTT4TransformerP,
    p_ema: ModelEMA,
    opt: torch.optim.Optimizer,
    p_buf: deque,
    pass_buf: deque,
    bid_buf: deque,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    label_smooth: float,
    bid_every: int = 3,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    seed: int,
) -> dict[str, float]:
    pc = np.concatenate([x[0] for x in p_buf], axis=0)
    ps = np.concatenate([x[1] for x in p_buf], axis=0)
    pg = np.concatenate([x[2] for x in p_buf], axis=0)
    pcl = np.concatenate([x[3] for x in p_buf], axis=0)
    pm = np.concatenate([x[4] for x in p_buf], axis=0)
    ppi = np.concatenate([x[5] for x in p_buf], axis=0)
    pbel = np.concatenate([x[6] for x in p_buf], axis=0)
    n = len(pc)
    if n < 32:
        return {"p_loss": 0.0, "p_top1": 0.0, "bel_acc": 0.0, "pass_ce": 0.0, "bid_ce": 0.0, "bid_acc": 0.0}

    has_pass = bool(pass_buf) and sum(len(x[0]) for x in pass_buf) >= 32
    if has_pass:
        pa_pc = np.concatenate([x[0] for x in pass_buf], axis=0)
        pa_ps = np.concatenate([x[1] for x in pass_buf], axis=0)
        pa_pg = np.concatenate([x[2] for x in pass_buf], axis=0)
        pa_pcl = np.concatenate([x[3] for x in pass_buf], axis=0)
        pa_hm = np.concatenate([x[4] for x in pass_buf], axis=0)
        pa_tgt = np.concatenate([x[5] for x in pass_buf], axis=0)
        n_pass = len(pa_pc)
    else:
        n_pass = 0

    has_bid = bool(bid_buf) and sum(len(x[0]) for x in bid_buf) >= 32
    if has_bid:
        bd_pc = np.concatenate([x[0] for x in bid_buf], axis=0)
        bd_ps = np.concatenate([x[1] for x in bid_buf], axis=0)
        bd_pg = np.concatenate([x[2] for x in bid_buf], axis=0)
        bd_pcl = np.concatenate([x[3] for x in bid_buf], axis=0)
        bd_mask = np.concatenate([x[4] for x in bid_buf], axis=0)
        bd_tgt = np.concatenate([x[5] for x in bid_buf], axis=0)
        n_bid = len(bd_pc)
    else:
        n_bid = 0

    for g in opt.param_groups:
        g["lr"] = lr

    p_net.train()
    rng = np.random.default_rng(seed)
    dev_type = device.type
    tot_pl = 0.0
    tot_hits = 0
    tot_cnt = 0
    tot_bel_hits = 0
    tot_bel_cnt = 0
    tot_pass_ce = 0.0
    pass_steps = 0
    tot_bid_ce = 0.0
    tot_bid_hits = 0
    tot_bid_cnt = 0
    bid_steps = 0
    steps = 0

    for ep in range(epochs):
        t_ep = time.perf_counter()
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 16:
                continue
            t_pc = torch.from_numpy(pc[idx]).to(device, dtype=torch.float32, non_blocking=True)
            t_ps = torch.from_numpy(ps[idx]).to(device, dtype=torch.float32, non_blocking=True)
            t_pg = torch.from_numpy(pg[idx]).to(device, dtype=torch.float32, non_blocking=True)
            t_pcl = torch.from_numpy(pcl[idx]).to(device, dtype=torch.float32, non_blocking=True)
            t_pm = torch.from_numpy(pm[idx] > 0).to(device, non_blocking=True)
            t_ppi = torch.from_numpy(ppi[idx]).to(device, non_blocking=True)
            t_bel = torch.from_numpy(pbel[idx]).long().to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    act_l, _, _, bel_l = p_net(t_pc, t_ps, t_pg, t_pcl)
            else:
                act_l, _, _, bel_l = p_net(t_pc, t_ps, t_pg, t_pcl)

            act_l = act_l.float().masked_fill(~t_pm, -1e9)
            logp = F.log_softmax(act_l, dim=-1)
            if label_smooth > 1e-6:
                leg_f = t_pm.float()
                u_leg = leg_f / leg_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                t_ppi_eff = (1.0 - label_smooth) * t_ppi + label_smooth * u_leg
            else:
                t_ppi_eff = t_ppi
            loss_p = -(t_ppi_eff * logp).sum(dim=-1).mean()

            bel_l = bel_l.float()
            seat_ok = t_pg[:, 45:48] > 0.5
            stub_ok = t_pg[:, 49:50] > 1e-6
            cls_ok = torch.cat([seat_ok, stub_ok], dim=-1)
            bel_l = bel_l.masked_fill(~cls_ok.unsqueeze(1), -1e9)
            valid_b = t_bel < 4
            if valid_b.any():
                loss_b = F.cross_entropy(bel_l[valid_b], t_bel[valid_b])
            else:
                loss_b = act_l.new_tensor(0.0)

            loss = loss_p + 0.35 * loss_b

            # Auxiliary PassHead batch every 3rd step
            if has_pass and (steps % 3 == 0):
                pidx = rng.integers(0, n_pass, size=min(256, n_pass))
                tp_pc = torch.from_numpy(pa_pc[pidx]).to(device, dtype=torch.float32, non_blocking=True)
                tp_ps = torch.from_numpy(pa_ps[pidx]).to(device, dtype=torch.float32, non_blocking=True)
                tp_pg = torch.from_numpy(pa_pg[pidx]).to(device, dtype=torch.float32, non_blocking=True)
                tp_pcl = torch.from_numpy(pa_pcl[pidx]).to(device, dtype=torch.float32, non_blocking=True)
                tp_hm = torch.from_numpy(pa_hm[pidx] > 0).to(device, non_blocking=True)
                tp_tgt = torch.from_numpy(pa_tgt[pidx]).to(device, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                        _, pass_l, _, _ = p_net(tp_pc, tp_ps, tp_pg, tp_pcl)
                else:
                    _, pass_l, _, _ = p_net(tp_pc, tp_ps, tp_pg, tp_pcl)
                pass_l = pass_l.float().masked_fill(~tp_hm, -1e9)
                loss_pass = -(tp_tgt * F.log_softmax(pass_l, dim=-1)).sum(dim=-1).mean()
                loss = loss + 0.25 * loss_pass
                tot_pass_ce += float(loss_pass.item())
                pass_steps += 1

            # Auxiliary BidHead batch (configurable cadence to prevent memorizing small bid buffers)
            if has_bid and (bid_every <= 1 or (steps % bid_every == 1)):
                bidx = rng.integers(0, n_bid, size=min(256, n_bid))
                tb_pc = torch.from_numpy(bd_pc[bidx]).to(device, dtype=torch.float32, non_blocking=True)
                tb_ps = torch.from_numpy(bd_ps[bidx]).to(device, dtype=torch.float32, non_blocking=True)
                tb_pg = torch.from_numpy(bd_pg[bidx]).to(device, dtype=torch.float32, non_blocking=True)
                tb_pcl = torch.from_numpy(bd_pcl[bidx]).to(device, dtype=torch.float32, non_blocking=True)
                tb_m = torch.from_numpy(bd_mask[bidx] > 0).to(device, non_blocking=True)
                tb_t = torch.from_numpy(bd_tgt[bidx]).long().to(device, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                        _, _, bid_l, _ = p_net(tb_pc, tb_ps, tb_pg, tb_pcl)
                else:
                    _, _, bid_l, _ = p_net(tb_pc, tb_ps, tb_pg, tb_pcl)
                bid_l = bid_l.float().masked_fill(~tb_m, -1e9)
                loss_bid = F.cross_entropy(bid_l, tb_t)
                loss = loss + 0.25 * loss_bid
                tot_bid_ce += float(loss_bid.item())
                tot_bid_hits += int((bid_l.argmax(dim=-1) == tb_t).sum().item())
                tot_bid_cnt += len(tb_t)
                bid_steps += 1

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(p_net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(p_net.parameters(), 1.0)
                opt.step()

            p_ema.update(p_net)

            tot_pl += float(loss_p.item())
            tot_hits += int((act_l.argmax(dim=-1) == t_ppi.argmax(dim=-1)).sum().item())
            tot_cnt += len(idx)
            if valid_b.any():
                tot_bel_hits += int((bel_l[valid_b].argmax(dim=-1) == t_bel[valid_b]).sum().item())
                tot_bel_cnt += int(valid_b.sum().item())
            steps += 1
        print(f"    [P ep {ep+1}/{epochs}] {n:,} rows in {time.perf_counter()-t_ep:.1f}s (lr={lr:.2e})", flush=True)

    return {
        "p_loss": tot_pl / max(1, steps),
        "p_top1": 100.0 * tot_hits / max(1, tot_cnt),
        "bel_acc": 100.0 * tot_bel_hits / max(1, tot_bel_cnt),
        "pass_ce": tot_pass_ce / max(1, pass_steps),
        "bid_ce": tot_bid_ce / max(1, bid_steps),
        "bid_acc": 100.0 * tot_bid_hits / max(1, tot_bid_cnt),
    }


def run_speed_check(v_net: UTT4TransformerV, p_net: UTT4TransformerP, device: torch.device, batch_size: int, compile_cuda: bool = False) -> None:
    print(f"\n=== UTT v4 LIVE GPU SPEED CHECK (device={device}, B={batch_size}, compile={compile_cuda}) ===", flush=True)
    ev, ep, _, _ = make_gpu_eval_fns_v4(
        v_net, p_net, device, use_amp=(device.type in ("cuda", "mps")), return_belief=True, compile_cuda=compile_cuda
    )
    rng = np.random.default_rng(42)
    for label, n_h, fi, fa, fp, target_h in [
        ("Phase A (N=200/48, 10k/rd)", min(256, batch_size), 200, 48, 0.25, 10000),
        ("Phase B (N=400/64,  8k/rd)", min(256, batch_size), 400, 64, 0.22, 8000),
    ]:
        rules = [sample_training_rules_v4(rng) for _ in range(n_h)]
        pool = VecUTT4SelfPlayPool(
            batch_size=min(batch_size, n_h), full_iters=fi, fast_iters=fa, full_prob=fp,
            pass_cands=48, endgame_tricks_left=2, use_belief=True, seed=99,
        )
        res = pool.generate_round(rules, ev, ep)
        pool.close()
        hps = n_h / max(float(res["sec"]), 1e-6)
        evps = int(res["total_evals"]) / max(float(res["sec"]), 1e-6) / 1000.0
        est_gen_min = (target_h / max(hps, 1e-6)) / 60.0
        print(
            f"  {label}: {n_h}h in {res['sec']:.1f}s ({hps:.2f} h/s, {evps:.1f}k ev/s) "
            f"-> est gen {est_gen_min:.1f} min + ~5 min train = ~{est_gen_min+5:.1f} min/rd",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train UTT v4 Universal Trick-Taking Transformer")
    parser.add_argument("--rounds", type=int, default=50, help="Target final round number (R01..rounds)")
    parser.add_argument("--phase-b-round", type=int, default=16, help="Round to ramp to Phase B (N=400 + Q_root)")
    parser.add_argument("--r0-hands", type=int, default=24000, help="R0 pure-C rollout bootstrap hands")
    parser.add_argument("--r0-workers", type=int, default=max(1, min(8, os.cpu_count() or 4)))
    parser.add_argument("--hands-phase-a", type=int, default=10000, help="Self-play hands/round in Phase A")
    parser.add_argument("--hands-phase-b", type=int, default=8000, help="Self-play hands/round in Phase B")
    parser.add_argument("--sp-batch", type=int, default=1024, help="Continuous-refill self-play pool size")
    parser.add_argument("--sp-chunk", type=int, default=2000, help="Hands per chunk to keep peak RAM < 1 GB")
    parser.add_argument("--full-iters-a", type=int, default=200)
    parser.add_argument("--fast-iters-a", type=int, default=48)
    parser.add_argument("--full-prob-a", type=float, default=0.25)
    parser.add_argument("--full-iters-b", type=int, default=400)
    parser.add_argument("--fast-iters-b", type=int, default=64)
    parser.add_argument("--full-prob-b", type=float, default=0.22)
    parser.add_argument("--alpha-q", type=float, default=0.35, help="KataGo Q_root blend weight in Phase B")
    parser.add_argument("--pass-cands", type=int, default=48)
    parser.add_argument("--endgame-tricks-left", type=int, default=2)
    parser.add_argument("--window", type=int, default=8, help="Replay buffer window in rounds")

    # Model sizes (default L4 sweet spot: V=3.2M d=192 L=6, P=5.5M d=256 L=6)
    parser.add_argument("--v-dim", type=int, default=DEFAULT_V_CFG.d_model)
    parser.add_argument("--v-heads", type=int, default=DEFAULT_V_CFG.n_heads)
    parser.add_argument("--v-layers", type=int, default=DEFAULT_V_CFG.n_layers)
    parser.add_argument("--v-ffn", type=int, default=DEFAULT_V_CFG.ffn_dim)
    parser.add_argument("--p-dim", type=int, default=DEFAULT_P_CFG.d_model)
    parser.add_argument("--p-heads", type=int, default=DEFAULT_P_CFG.n_heads)
    parser.add_argument("--p-layers", type=int, default=DEFAULT_P_CFG.n_layers)
    parser.add_argument("--p-ffn", type=int, default=DEFAULT_P_CFG.ffn_dim)

    # Optimization
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr-v", type=float, default=2.5e-4)
    parser.add_argument("--lr-p", type=float, default=3.5e-4)
    parser.add_argument("--wd-v", type=float, default=2e-2)
    parser.add_argument("--wd-p", type=float, default=2e-2)
    parser.add_argument("--epochs-p", type=int, default=2)
    parser.add_argument("--bid-every", type=int, default=3, help="Sample auxiliary BidHead batch every N P-steps")
    parser.add_argument("--label-smooth", type=float, default=0.04)
    parser.add_argument("--v-ema-decay", type=float, default=0.9995)
    parser.add_argument("--p-ema-decay", type=float, default=0.999)

    # Runtime & Sync
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "models"))
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--seed-ckpt", type=str, default="", help="Fallback seed checkpoint used ONLY if latest.pt does not exist")
    parser.add_argument("--seed-from-ema", action="store_true", help="Initialize both raw and EMA weights from seed-ckpt EMA weights")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--stop-at-round", type=int, default=-1)
    parser.add_argument("--max-round-min", type=float, default=0.0)
    parser.add_argument("--max-total-min", type=float, default=0.0)
    parser.add_argument("--speed-check", action="store_true", help="Run 30s live GPU speed check and exit")
    parser.add_argument("--gh-sync", action="store_true")
    parser.add_argument("--gh-repo", type=str, default="gzamoranoit/hearts-ai")
    parser.add_argument("--gh-tag", type=str, default="utt-v4-checkpoints")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "utt_v4_train_log.jsonl"
    latest_path = out_dir / "utt_v4_latest.pt"

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        use_amp = True
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
        gpu_name = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        use_amp = True
        amp_dtype = torch.float16
        scaler = None
        gpu_name = "Apple Silicon MPS"
    else:
        if args.require_gpu:
            raise RuntimeError("No GPU detected (--require-gpu set). Select L4/A100 GPU in Colab.")
        device = torch.device("cpu")
        use_amp = False
        amp_dtype = torch.bfloat16
        scaler = None
        gpu_name = "CPU"

    v_cfg = UTT4BackboneConfig(d_model=args.v_dim, n_heads=args.v_heads, n_layers=args.v_layers, ffn_dim=args.v_ffn, dropout=0.12)
    p_cfg = UTT4BackboneConfig(d_model=args.p_dim, n_heads=args.p_heads, n_layers=args.p_layers, ffn_dim=args.p_ffn, dropout=0.10)
    v_net = UTT4TransformerV(v_cfg).to(device)
    p_net = UTT4TransformerP(p_cfg).to(device)

    print(
        f"=== UTT v4 Training on {gpu_name} ({device}, amp={use_amp}/{amp_dtype}) ===\n"
        f"  V_v4: {count_parameters(v_net)/1e6:.2f}M params ({v_cfg.d_model}d x {v_cfg.n_layers}L, SwiGLU+QKNorm, HL-Gauss+Trick+Clause)\n"
        f"  P_v4: {count_parameters(p_net)/1e6:.2f}M params ({p_cfg.d_model}d x {p_cfg.n_layers}L, SwiGLU+QKNorm, Act+Pass+Bid+Belief)",
        flush=True,
    )

    if args.speed_check:
        run_speed_check(v_net, p_net, device, args.sp_batch, compile_cuda=args.compile)
        return

    gh_sync = GitHubReleaseSync(args.gh_repo, args.gh_tag) if args.gh_sync else None
    if gh_sync and gh_sync.enabled:
        print(f"  [GH-Sync] Active -> {args.gh_repo} [Draft Release: {args.gh_tag}]", flush=True)
        gh_sync.download_if_present(["utt_v4_latest.pt", "utt_v4_train_log.jsonl"], out_dir)
    elif args.gh_sync:
        print("  [GH-Sync] Requested but GH_TOKEN missing — running local-only.", flush=True)

    v_ema = ModelEMA(v_net, decay=args.v_ema_decay)
    p_ema = ModelEMA(p_net, decay=args.p_ema_decay)
    opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr_v, weight_decay=args.wd_v)
    opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr_p, weight_decay=args.wd_p)

    start_round = 0
    if args.resume:
        resume_path = Path(args.resume)
    elif latest_path.exists():
        resume_path = latest_path
    elif args.seed_ckpt and Path(args.seed_ckpt).exists():
        resume_path = Path(args.seed_ckpt)
    else:
        resume_path = None
    if resume_path and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        seeding_ema = bool(args.seed_from_ema and resume_path != latest_path and "opt_v" not in ck)
        v_init_sd = ck["v_ema_state_dict"] if (seeding_ema and "v_ema_state_dict" in ck) else ck["v_state_dict"]
        p_init_sd = ck["p_ema_state_dict"] if (seeding_ema and "p_ema_state_dict" in ck) else ck["p_state_dict"]
        v_net.load_state_dict(v_init_sd)
        p_net.load_state_dict(p_init_sd)
        if "v_ema_state_dict" in ck:
            v_ema.ema.load_state_dict(ck["v_ema_state_dict"])
        else:
            v_ema.ema.load_state_dict(v_init_sd)
        if "p_ema_state_dict" in ck:
            p_ema.ema.load_state_dict(ck["p_ema_state_dict"])
        else:
            p_ema.ema.load_state_dict(p_init_sd)
        v_ema.ema.to(device).eval()
        p_ema.ema.to(device).eval()
        v_ema.num_updates = int(ck.get("v_ema_updates", 5000))
        p_ema.num_updates = int(ck.get("p_ema_updates", 5000))
        if "opt_v" in ck:
            opt_v.load_state_dict(ck["opt_v"])
        if "opt_p" in ck:
            opt_p.load_state_dict(ck["opt_p"])
        start_round = int(ck.get("round", 0)) + 1
        tag_mode = "seed-EMA" if seeding_ema else "resume"
        print(f"  [Resume/{tag_mode}] Loaded {resume_path.name} -> starting at R{start_round:02d}", flush=True)

    v_train_mod = torch.compile(v_net, dynamic=True) if (args.compile and device.type == "cuda") else v_net
    p_train_mod = torch.compile(p_net, dynamic=True) if (args.compile and device.type == "cuda") else p_net
    # Build compiled EMA fast-path inference wrappers ONCE (share live EMA tensors in-place, zero recompiles!)
    ev_ema_infer, ep_ema_infer, _, _ = make_gpu_eval_fns_v4(
        v_ema.ema, p_ema.ema, device, use_amp=use_amp, return_belief=True, compile_cuda=args.compile
    )

    # Load all 4 strictly read-only Zero-Shot Probes (~40 KB total, replayed in ~0.4s)
    probe_specs = [
        ("hearts", ROOT / "utt_v4/probe_hearts_v4.npz", HEARTS_V4, True, False),
        ("sp2v2", ROOT / "utt_v4/probe_spades2v2_v4.npz", SPADES_2V2_V4, False, False),
        ("ohhell", ROOT / "utt_v4/probe_ohhell_v4.npz", OH_HELL_H7_V4, False, True),
        ("combo", ROOT / "utt_v4/probe_combo_playonly_v4.npz", CUSTOM_COMBO_PARITY_V4, True, False),
    ]
    probes = {}
    for k, pth, r, hp, io in probe_specs:
        if pth.exists():
            probes[k] = replay_probe_v4(pth, r, has_pass=hp, is_ohhell=io)
    print("  Loaded read-only probes: " + ", ".join(f"{k}(V={len(v['vc'])},P={len(v['pc'])})" for k, v in probes.items()), flush=True)

    v_buf: deque = deque(maxlen=args.window)
    p_buf: deque = deque(maxlen=args.window)
    pass_buf: deque = deque(maxlen=args.window)
    bid_buf: deque = deque(maxlen=args.window)

    end_round = args.rounds if args.stop_at_round < 0 else min(args.rounds, args.stop_at_round)
    t_session_start = time.perf_counter()

    for rd in range(start_round, end_round + 1):
        t_rd = time.perf_counter()
        rng_rd = np.random.default_rng(args.seed + rd * 100003)

        if rd == 0:
            res = generate_r0_rollout_bootstrap(
                args.r0_hands,
                full_iters=min(160, args.full_iters_a),
                fast_iters=args.fast_iters_a,
                full_prob=args.full_prob_a,
                c_puct=1.25,
                fpu=0.08,
                dir_eps=0.20,
                pass_cands=args.pass_cands,
                eg_left=args.endgame_tricks_left,
                seed=args.seed,
                n_workers=args.r0_workers,
            )
            phase_tag = "R00-BOOT"
            n_hands = args.r0_hands
            alpha_q = 0.0
            total_evals = 0
        else:
            is_phase_b = rd >= args.phase_b_round
            phase_tag = "PH-B" if is_phase_b else "PH-A"
            n_hands = args.hands_phase_b if is_phase_b else args.hands_phase_a
            fi = args.full_iters_b if is_phase_b else args.full_iters_a
            fa = args.fast_iters_b if is_phase_b else args.fast_iters_a
            fp = args.full_prob_b if is_phase_b else args.full_prob_a
            alpha_q = args.alpha_q if is_phase_b else 0.0

            rules_list = [sample_training_rules_v4(rng_rd) for _ in range(n_hands)]
            # Chunked generation keeps peak generation RAM < 1 GB & stores compact float16 features!
            ch_sz = max(args.sp_batch, args.sp_chunk) if n_hands > args.sp_chunk else n_hands
            n_chunks = (n_hands + ch_sz - 1) // ch_sz
            parts = []
            tot_gen_sec = 0.0
            total_evals = 0
            pool = VecUTT4SelfPlayPool(
                batch_size=min(args.sp_batch, ch_sz),
                full_iters=fi,
                fast_iters=fa,
                full_prob=fp,
                c_puct=1.25,
                fpu_reduction=0.08,
                dirichlet_eps=0.20,
                pass_cands=args.pass_cands,
                endgame_tricks_left=args.endgame_tricks_left,
                use_belief=True,
                seed=args.seed + rd * 7919,
            )
            try:
                done_h = 0
                for ci in range(n_chunks):
                    c_rules = rules_list[ci * ch_sz : (ci + 1) * ch_sz]
                    c_res = pool.generate_round(c_rules, ev_ema_infer, ep_ema_infer)
                    tot_gen_sec += float(c_res["sec"])
                    total_evals += int(c_res["total_evals"])
                    done_h += len(c_rules)
                    # Compress feature tensors to float16 immediately (cuts host RAM & PCIe traffic 2x!)
                    for fk in ("vc", "vs", "vg", "vcl", "pc", "ps", "pg", "pcl", "pass_pc", "pass_ps", "pass_pg", "pass_pcl", "bid_pc", "bid_ps", "bid_pg", "bid_pcl"):
                        c_res[fk] = c_res[fk].astype(np.float16, copy=False)
                    parts.append(c_res)
                    print(
                        f"  [R{rd:02d}/{phase_tag} chunk {ci+1}/{n_chunks}] {done_h}/{n_hands} hands | "
                        f"{c_res['sec']:.1f}s ({len(c_rules)/max(c_res['sec'],1e-6):.1f} h/s, "
                        f"{int(c_res['total_evals'])/max(c_res['sec'],1e-6)/1000:.1f}k ev/s, "
                        f"pass={len(c_res['pass_pc'])}, bid={len(c_res['bid_pc'])})",
                        flush=True,
                    )
            finally:
                pool.close()
            arr_keys = (
                "vc", "vs", "vg", "vcl", "vy", "vmask", "vaux", "vq", "vq_valid",
                "pc", "ps", "pg", "pcl", "pm", "ppi", "pbel",
                "pass_pc", "pass_ps", "pass_pg", "pass_pcl", "pass_hm", "pass_tgt",
                "bid_pc", "bid_ps", "bid_pg", "bid_pcl", "bid_mask", "bid_tgt",
            )
            res = {k: np.concatenate([p[k] for p in parts], axis=0) for k in arr_keys}
            res["sec"] = tot_gen_sec
            res["total_evals"] = total_evals
            del parts

        gen_sec = float(res["sec"])
        # Ensure R0 features are also stored in compact float16 in the replay buffer (peak RAM ~14 GB instead of ~38 GB!)
        for fk in ("vc", "vs", "vg", "vcl", "pc", "ps", "pg", "pcl", "pass_pc", "pass_ps", "pass_pg", "pass_pcl", "bid_pc", "bid_ps", "bid_pg", "bid_pcl"):
            if res[fk].dtype != np.float16:
                res[fk] = res[fk].astype(np.float16, copy=False)
        v_buf.append((res["vc"], res["vs"], res["vg"], res["vcl"], res["vy"], res["vmask"], res["vaux"], res["vq"], res["vq_valid"]))
        p_buf.append((res["pc"], res["ps"], res["pg"], res["pcl"], res["pm"], res["ppi"], res["pbel"]))
        if len(res["pass_pc"]) > 0:
            pass_buf.append((res["pass_pc"], res["pass_ps"], res["pass_pg"], res["pass_pcl"], res["pass_hm"], res["pass_tgt"]))
        if len(res["bid_pc"]) > 0:
            bid_buf.append((res["bid_pc"], res["bid_ps"], res["bid_pg"], res["bid_pcl"], res["bid_mask"], res["bid_tgt"]))

        # Smooth global cosine LR schedule across the entire run (no per-round cosine restart oscillation!)
        prog = min(1.0, max(0.0, (rd - 1) / max(1, args.rounds - 1))) if rd >= 1 else 0.0
        cos_fac = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))
        buf_scale = min(1.0, len(v_buf) / 3.0) if (start_round > 0 and rd >= start_round) else 1.0
        lr_v_rd = args.lr_v * cos_fac * buf_scale
        lr_p_rd = args.lr_p * cos_fac * buf_scale

        ep_v_rd = 2 if rd <= 3 else 1
        ls_rd = args.label_smooth if rd >= 6 else 0.0

        t_trn = time.perf_counter()
        v_stats = train_v_epoch(
            v_train_mod, v_ema, opt_v, v_buf,
            device=device, epochs=ep_v_rd, batch_size=args.batch_size,
            lr=lr_v_rd, alpha_q=alpha_q, use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler, seed=args.seed + rd * 31,
        )
        p_stats = train_p_epoch(
            p_train_mod, p_ema, opt_p, p_buf, pass_buf, bid_buf,
            device=device, epochs=args.epochs_p, batch_size=args.batch_size,
            lr=lr_p_rd, label_smooth=ls_rd, bid_every=args.bid_every,
            use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler, seed=args.seed + rd * 53,
        )
        trn_sec = time.perf_counter() - t_trn

        # Evaluate all 4 read-only zero-shot probes (EMA + raw)
        zs_ema = {k: eval_zero_shot_probe_v4(v_ema.ema, p_ema.ema, pr, device, use_amp=use_amp, amp_dtype=amp_dtype) for k, pr in probes.items()}
        zs_raw = {k: eval_zero_shot_probe_v4(v_net, p_net, pr, device, use_amp=use_amp, amp_dtype=amp_dtype) for k, pr in probes.items()}

        ckpt_path = out_dir / f"utt_v4_r{rd:02d}.pt"
        extra_slim = {
            "round": rd,
            "phase": phase_tag,
            "v_ema_updates": v_ema.num_updates,
            "p_ema_updates": p_ema.num_updates,
            "train_v": v_stats,
            "train_p": p_stats,
            "zs_ema": zs_ema,
            "zs_raw": zs_raw,
        }
        extra_full = {**extra_slim, "opt_v": opt_v.state_dict(), "opt_p": opt_p.state_dict()}
        # Archived round checkpoints omit AdamW momentum states (2x smaller & 2x faster GitHub sync!)
        save_utt4_ckpt(ckpt_path, v_net, p_net, v_ema=v_ema, p_ema=p_ema, extra=extra_slim)
        save_utt4_ckpt(latest_path, v_net, p_net, v_ema=v_ema, p_ema=p_ema, extra=extra_full)

        rec = {
            "round": rd,
            "phase": phase_tag,
            "hands": n_hands,
            "gen_sec": round(gen_sec, 1),
            "trn_sec": round(trn_sec, 1),
            "hps": round(n_hands / max(gen_sec, 1e-6), 2),
            "kevps": round(total_evals / max(gen_sec, 1e-6) / 1000.0, 1),
            "lr_v": lr_v_rd,
            "lr_p": lr_p_rd,
            "alpha_q": alpha_q,
            "train_v": {k: round(v, 5) for k, v in v_stats.items()},
            "train_p": {k: round(v, 4) for k, v in p_stats.items()},
            "zs_ema": {k: {mk: round(mv, 4) for mk, mv in m.items()} for k, m in zs_ema.items()},
            "zs_raw": {k: {mk: round(mv, 4) for mk, mv in m.items()} for k, m in zs_raw.items()},
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        if gh_sync and gh_sync.enabled:
            n_up = gh_sync.upload_files([ckpt_path, latest_path, log_path], replace_existing=True)
            print(f"  [GH-Sync] Backed up R{rd:02d} ({n_up} files) -> {args.gh_repo} [{args.gh_tag}]", flush=True)

        # Crisp round summary
        h_e = zs_ema.get("hearts", {}); h_r = zs_raw.get("hearts", {})
        s_e = zs_ema.get("sp2v2", {})
        o_e = zs_ema.get("ohhell", {})
        c_e = zs_ema.get("combo", {})
        print(
            f"[R{rd:02d}/{args.rounds} {phase_tag}] gen={gen_sec:.1f}s ({rec['hps']:.1f} h/s, {rec['kevps']:.1f}k ev/s) "
            f"trn={trn_sec:.1f}s | Trn: V_mse={v_stats['v_mse']:.4f} P={p_stats['p_loss']:.3f}/{p_stats['p_top1']:.1f}% "
            f"bel={p_stats['bel_acc']:.1f}% passCE={p_stats['pass_ce']:.2f} bidAcc={p_stats['bid_acc']:.1f}%\n"
            f"   ZS-HEARTS: V_ema={h_e.get('v_mse',0):.4f} (raw={h_r.get('v_mse',0):.4f}) top1={h_e.get('p_top1',0):.1f}% "
            f"pass3={h_e.get('pass_top3',0):.1f}% bel={h_e.get('bel_acc',0):.1f}%\n"
            f"   ZS-SP2v2 : R_ema={s_e.get('v_corr',0):+.3f} top1={s_e.get('p_top1',0):.1f}% bel={s_e.get('bel_acc',0):.1f}% | "
            f"ZS-OHHELL: R_ema={o_e.get('v_corr',0):+.3f} top1={o_e.get('p_top1',0):.1f}% bid={o_e.get('bid_acc',0):.1f}%/{o_e.get('bid_mae',0):.2f} | "
            f"ZS-COMBO : R_ema={c_e.get('v_corr',0):+.3f} mse={c_e.get('v_mse',0):.4f} top1={c_e.get('p_top1',0):.1f}%",
            flush=True,
        )

        # R15 Canary Gate Check vs UTT v3
        if rd == 15 and "hearts" in zs_ema and "combo" in zs_ema:
            print(
                "\n=== R15 CANARY GATE vs UTT v3 BENCHMARKS ===\n"
                f"  Hearts V_ema   : {h_e['v_mse']:.4f} (target < 0.052; v3 best=0.0560)\n"
                f"  Hearts Belief  : {h_e['bel_acc']:.1f}% (target > 52%; v3 best=47.6%)\n"
                f"  Combo V_corr   : {c_e['v_corr']:+.3f} (target > +0.78; v3 R15=+0.698)\n"
                f"  OhHell R_ema   : {o_e['v_corr']:+.3f} (target > +0.67; v3 best=+0.641)\n",
                flush=True,
            )

        rd_min = (time.perf_counter() - t_rd) / 60.0
        tot_min = (time.perf_counter() - t_session_start) / 60.0
        if args.max_round_min > 0 and rd_min > args.max_round_min:
            print(f"  [Guardrail] Round took {rd_min:.1f} min > max_round_min={args.max_round_min:.1f} -> stopping cleanly.", flush=True)
            break
        if args.max_total_min > 0 and tot_min >= args.max_total_min:
            print(f"  [Guardrail] Total elapsed {tot_min:.1f} min >= max_total_min={args.max_total_min:.1f} -> stopping cleanly.", flush=True)
            break


if __name__ == "__main__":
    main()
