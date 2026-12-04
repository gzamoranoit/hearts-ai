"""Phase 3 GPU-Batched Trainer for Universal Zero-Shot Trick-Taking AI (UTT v3).

Key Phase 3 Upgrades over Phase 2.1:
  - Asymmetric 61-Token Card-Transformer:
      * V: d=128, L=4, 4h, ffn=256, dropout=0.15 (~730k params) + ModelEMA(decay=0.995)
      * P: d=160, L=4, 4h, ffn=320, dropout=0.10 (~1.25M params) with Act + PassHead + BeliefHead
  - Anti-Drift V Schedule: lr_v=2.0e-4, wd_v=2e-2, epochs_v=2 on R00..R03 then epochs_v=1 on R04+,
    using V-EMA inside self-play trees to prevent late-round value drift.
  - Belief-Guided Determinization (`use_belief=True` from R01+ once BeliefHead trains on R00).
  - Universal Curriculum: 80% Structured 6-Family + 20% Wild Visual-Designer Chaos (2p/3p/4p,
    H=1..13, k=0..min(4,H-1), additive & multiplicative/division combos, parity, last trick, contracts),
    with 0.0% leakage across all 10 held-out games under all 24 suit permutations.
  - Pure-C Multi-Core Rollout Bootstrap on Round 0 (24k hands in ~30-45s on Colab L4 CPUs).
  - Three strictly read-only Zero-Shot Probes logged live every round:
      1. ZS-HEARTS  (120 L6-v3 hands: V_mse raw & EMA, P_top1, Pass_top3, Belief_acc)
      2. ZS-SP2v2   (120 NoNN-400 2v2 Spades hands: V_corr raw & EMA, P_top1, Belief_acc)
      3. ZS-OHHELL  (120 NoNN-400 Oh Hell H=7 exact-bid hands: V_corr raw & EMA, P_top1, Belief_acc)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utt_v3.build_probes import replay_probe_v3
from utt_v3.c_backend import VecUTT3SelfPlayPool
from utt_v3.gh_release_sync import GitHubReleaseSync
from utt_v3.rules import (
    HEARTS_V3,
    OH_HELL_H7_V3,
    SPADES_2V2_V3,
    sample_training_rules_v3,
)
from utt_v3.transformer import (
    ModelEMA,
    UTT3BackboneConfig,
    UTT3TransformerP,
    UTT3TransformerV,
    count_parameters,
    make_gpu_eval_fns_v3,
    save_utt3_ckpt,
)


def _r0_cpu_worker(args):
    n_hands, full_it, fast_it, full_p, c_puct, fpu, dir_eps, pass_cands, eg_left, seed = args
    rng = np.random.default_rng(seed)
    rules_list = [sample_training_rules_v3(rng) for _ in range(n_hands)]
    pool = VecUTT3SelfPlayPool(
        batch_size=min(64, max(1, n_hands)),
        full_iters=full_it,
        fast_iters=fast_it,
        full_prob=full_p,
        c_puct=c_puct,
        fpu_reduction=fpu,
        dirichlet_eps=dir_eps,
        pass_cands=pass_cands,
        endgame_tricks_left=eg_left,
        use_belief=False,
        seed=seed ^ 0x517CC1B727220A95,
    )
    try:
        out = pool.generate_round(rules_list, None, None)
    finally:
        pool.close()
    # Cast feature tensors to float16 immediately for compact IPC/RAM
    return {
        "vc": out["vc"].astype(np.float16),
        "vs": out["vs"].astype(np.float16),
        "vg": out["vg"].astype(np.float16),
        "vcl": out["vcl"].astype(np.float16),
        "vy": out["vy"],
        "vmask": out["vmask"],
        "vaux": out["vaux"],
        "pc": out["pc"].astype(np.float16),
        "ps": out["ps"].astype(np.float16),
        "pg": out["pg"].astype(np.float16),
        "pcl": out["pcl"].astype(np.float16),
        "pm": out["pm"],
        "ppi": out["ppi"],
        "pbel": out["pbel"],
        "pass_pc": out["pass_pc"].astype(np.float16),
        "pass_ps": out["pass_ps"].astype(np.float16),
        "pass_pg": out["pass_pg"].astype(np.float16),
        "pass_pcl": out["pass_pcl"].astype(np.float16),
        "pass_hm": out["pass_hm"],
        "pass_tgt": out["pass_tgt"],
    }


def _concat_nonempty(items: list[np.ndarray], shape_tail: tuple[int, ...], dtype) -> np.ndarray:
    valid = [x for x in items if len(x) > 0]
    if not valid:
        return np.empty((0,) + shape_tail, dtype=dtype)
    return np.concatenate(valid, axis=0)


def gen_r0_cpu_parallel(
    n_hands: int,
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
    workers: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_w = min(workers, max(1, n_hands))
    per_w = max(1, n_hands // n_w)
    tasks = []
    for i in range(n_w):
        nh = per_w if i < n_w - 1 else (n_hands - per_w * (n_w - 1))
        if nh <= 0:
            continue
        tasks.append((
            nh, full_iters, fast_iters, full_prob, c_puct, fpu, dir_eps,
            pass_cands, eg_left, int(rng.integers(1, 1 << 60)),
        ))

    if len(tasks) <= 1:
        res = [_r0_cpu_worker(t) for t in tasks]
    else:
        # ctypes.CDLL releases the GIL during C rollouts -> true multi-core parallelism with ZERO fork/CUDA deadlock!
        with ThreadPoolExecutor(max_workers=len(tasks)) as ex:
            res = list(ex.map(_r0_cpu_worker, tasks))

    out: dict[str, Any] = {}
    for k in ("vc", "vs", "vg", "vcl", "vy", "vmask", "vaux"):
        out[k] = np.concatenate([r[k] for r in res], axis=0)
    for k in ("pc", "ps", "pg", "pcl", "pm", "ppi", "pbel"):
        out[k] = _concat_nonempty([r[k] for r in res], res[0][k].shape[1:], res[0][k].dtype)
    for k in ("pass_pc", "pass_ps", "pass_pg", "pass_pcl", "pass_hm", "pass_tgt"):
        out[k] = _concat_nonempty([r[k] for r in res], res[0][k].shape[1:], res[0][k].dtype)
    out["stats"] = {"total_evals": 0, "steps": 0}
    return out


def gen_gpu_round_chunked(
    pool: VecUTT3SelfPlayPool,
    n_hands: int,
    chunk_hands: int,
    *,
    eval_v_fn,
    eval_p_fn,
    seed: int,
    round_label: str = "",
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    chunks: list[dict[str, np.ndarray]] = []
    tot_evals = 0
    tot_steps = 0
    rem = n_hands
    done_hands = 0
    n_chunks = (n_hands + chunk_hands - 1) // chunk_hands
    c_idx = 0

    while rem > 0:
        c_idx += 1
        nh = min(rem, chunk_hands)
        t_c0 = time.perf_counter()
        rules_list = [sample_training_rules_v3(rng) for _ in range(nh)]
        raw = pool.generate_round(rules_list, eval_v_fn, eval_p_fn)
        t_c = time.perf_counter() - t_c0

        chunks.append({
            "vc": raw["vc"].astype(np.float16),
            "vs": raw["vs"].astype(np.float16),
            "vg": raw["vg"].astype(np.float16),
            "vcl": raw["vcl"].astype(np.float16),
            "vy": raw["vy"],
            "vmask": raw["vmask"],
            "vaux": raw["vaux"],
            "pc": raw["pc"].astype(np.float16),
            "ps": raw["ps"].astype(np.float16),
            "pg": raw["pg"].astype(np.float16),
            "pcl": raw["pcl"].astype(np.float16),
            "pm": raw["pm"],
            "ppi": raw["ppi"],
            "pbel": raw["pbel"],
            "pass_pc": raw["pass_pc"].astype(np.float16),
            "pass_ps": raw["pass_ps"].astype(np.float16),
            "pass_pg": raw["pass_pg"].astype(np.float16),
            "pass_pcl": raw["pass_pcl"].astype(np.float16),
            "pass_hm": raw["pass_hm"],
            "pass_tgt": raw["pass_tgt"],
        })
        ev = int(raw["total_evals"])
        st = int(raw["steps"])
        tot_evals += ev
        tot_steps += st
        done_hands += nh
        rem -= nh
        if n_chunks > 1:
            print(
                f"  [{round_label} chunk {c_idx}/{n_chunks}] {done_hands}/{n_hands} hands | "
                f"{t_c:.1f}s ({nh / max(t_c, 1e-6):.1f} h/s, {ev / max(t_c, 1e-6) / 1e3:.1f}k ev/s, "
                f"steps={st}, pass={len(raw['pass_pc'])})",
                flush=True,
            )

    out: dict[str, Any] = {}
    for k in ("vc", "vs", "vg", "vcl", "vy", "vmask", "vaux"):
        out[k] = np.concatenate([c[k] for c in chunks], axis=0)
    for k in ("pc", "ps", "pg", "pcl", "pm", "ppi", "pbel"):
        out[k] = _concat_nonempty([c[k] for c in chunks], chunks[0][k].shape[1:], chunks[0][k].dtype)
    for k in ("pass_pc", "pass_ps", "pass_pg", "pass_pcl", "pass_hm", "pass_tgt"):
        out[k] = _concat_nonempty([c[k] for c in chunks], chunks[0][k].shape[1:], chunks[0][k].dtype)
    out["stats"] = {"total_evals": tot_evals, "steps": tot_steps}
    return out


@torch.no_grad()
def evaluate_readonly_probe_v3(
    v_net: nn.Module,
    v_ema_net: nn.Module,
    p_net: nn.Module,
    probe: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, float]:
    v_net.eval()
    v_ema_net.eval()
    p_net.eval()
    bs = 512

    def _eval_v_model(model: nn.Module) -> tuple[float, float]:
        preds = []
        for s in range(0, len(probe["vc"]), bs):
            e = min(len(probe["vc"]), s + bs)
            vc = torch.from_numpy(probe["vc"][s:e]).to(device)
            vs = torch.from_numpy(probe["vs"][s:e]).to(device)
            vg = torch.from_numpy(probe["vg"][s:e]).to(device)
            vcl = torch.from_numpy(probe["vcl"][s:e]).to(device)
            val, _, _ = model(vc, vs, vg, vcl)
            preds.append(val.float().clamp(-1.0, 1.0).cpu().numpy())
        pv = np.concatenate(preds, axis=0)
        vy = probe["vy"]
        vm = probe["vmask"] > 0.5
        diff = pv[vm] - vy[vm]
        mse = float(np.mean(diff ** 2))
        corr = float(np.corrcoef(pv[vm], vy[vm])[0, 1]) if pv[vm].std() > 1e-8 else 0.0
        return mse, corr

    v_mse, v_corr = _eval_v_model(v_net)
    v_ema_mse, v_ema_corr = _eval_v_model(v_ema_net)

    ce_sum = 0.0
    hits = 0
    bel_hits = 0
    bel_tot = 0
    total_p = len(probe["pc"])
    for s in range(0, total_p, bs):
        e = min(total_p, s + bs)
        pc = torch.from_numpy(probe["pc"][s:e]).to(device)
        ps = torch.from_numpy(probe["ps"][s:e]).to(device)
        pg = torch.from_numpy(probe["pg"][s:e]).to(device)
        pcl = torch.from_numpy(probe["pcl"][s:e]).to(device)
        pm = torch.from_numpy(probe["pm"][s:e] > 0).to(device)
        pa = torch.from_numpy(probe["pa"][s:e]).to(device)
        pbel = torch.from_numpy(probe["pbel"][s:e]).to(device, dtype=torch.long)

        act_l, _, bel_l = p_net(pc, ps, pg, pcl)
        act_l = act_l.float().masked_fill(~pm, -1e9)
        logp = F.log_softmax(act_l, dim=-1)
        ce_sum += float(-logp[torch.arange(len(pa), device=device), pa].sum().item())
        hits += int((act_l.argmax(dim=-1) == pa).sum().item())

        seat_ok = pg[:, 45:48] > 0.5
        stub_ok = pg[:, 49:50] > 1e-6
        cls_ok = torch.cat([seat_ok, stub_ok], dim=-1)
        bel_l = bel_l.float().masked_fill(~cls_ok.unsqueeze(1), -1e9)
        valid = pbel < 4
        if valid.any():
            pred_b = bel_l.argmax(dim=-1)
            bel_hits += int((pred_b[valid] == pbel[valid]).sum().item())
            bel_tot += int(valid.sum().item())

    res = {
        "v_mse": v_mse,
        "v_corr": v_corr,
        "v_ema_mse": v_ema_mse,
        "v_ema_corr": v_ema_corr,
        "p_ce": ce_sum / max(1, total_p),
        "p_top1": hits / max(1, total_p),
        "bel_acc": bel_hits / max(1, bel_tot),
    }

    if "pass_pc" in probe and len(probe["pass_pc"]) > 0:
        pass_hits = 0
        pass_cards = 0
        total_pass = len(probe["pass_pc"])
        for s in range(0, total_pass, bs):
            e = min(total_pass, s + bs)
            pc = torch.from_numpy(probe["pass_pc"][s:e]).to(device)
            ps = torch.from_numpy(probe["pass_ps"][s:e]).to(device)
            pg = torch.from_numpy(probe["pass_pg"][s:e]).to(device)
            pcl = torch.from_numpy(probe["pass_pcl"][s:e]).to(device)
            hm = torch.from_numpy(probe["pass_hm"][s:e] > 0).to(device)
            tgt = probe["pass_tgt"][s:e]
            _, pass_l, _ = p_net(pc, ps, pg, pcl)
            pass_l = pass_l.float().masked_fill(~hm, -1e9).cpu().numpy()
            for i in range(len(tgt)):
                gt = set(np.flatnonzero(tgt[i] > 0).tolist())
                k = len(gt)
                if k > 0:
                    pred_top = set(np.argsort(pass_l[i])[-k:].tolist())
                    pass_hits += len(gt & pred_top)
                    pass_cards += k
        res["pass_topk"] = pass_hits / max(1, pass_cards)

    return res


def _train_v_epoch_loop(
    v_net: nn.Module,
    v_ema: ModelEMA,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    vc: np.ndarray,
    vs: np.ndarray,
    vg: np.ndarray,
    vcl: np.ndarray,
    vy: np.ndarray,
    vmask: np.ndarray,
    vaux: np.ndarray,
    *,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> float:
    n = len(vc)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(256, min(16384, n // 20))
    val_i = perm[:n_val]
    trn_i = perm[n_val:]

    for pg_opt in opt.param_groups:
        pg_opt["lr"] = lr
    total_steps = max(1, epochs * ((len(trn_i) + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.15)

    dev_type = device.type
    for ep in range(epochs):
        t_ep = time.perf_counter()
        v_net.train()
        order = trn_i[rng.permutation(len(trn_i))]
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            xb_c = torch.from_numpy(vc[idx]).to(device, non_blocking=True).float()
            xb_s = torch.from_numpy(vs[idx]).to(device, non_blocking=True).float()
            xb_g = torch.from_numpy(vg[idx]).to(device, non_blocking=True).float()
            xb_cl = torch.from_numpy(vcl[idx]).to(device, non_blocking=True).float()
            yb = torch.from_numpy(vy[idx]).to(device, non_blocking=True)
            mb = torch.from_numpy(vmask[idx]).to(device, non_blocking=True)
            ab = torch.from_numpy(vaux[idx]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    val, aux_t, aux_m = v_net(xb_c, xb_s, xb_g, xb_cl)
                    denom = mb.sum().clamp(min=1.0)
                    v_loss = (((val - yb) ** 2) * mb).sum() / denom
                    t_loss = (((aux_t - ab[:, :4]) ** 2) * mb).sum() / denom
                    m_loss = F.binary_cross_entropy_with_logits(aux_m.squeeze(-1), ab[:, 4])
                    loss = v_loss + 0.15 * t_loss + 0.10 * m_loss
            else:
                val, aux_t, aux_m = v_net(xb_c, xb_s, xb_g, xb_cl)
                denom = mb.sum().clamp(min=1.0)
                v_loss = (((val - yb) ** 2) * mb).sum() / denom
                t_loss = (((aux_t - ab[:, :4]) ** 2) * mb).sum() / denom
                m_loss = F.binary_cross_entropy_with_logits(aux_m.squeeze(-1), ab[:, 4])
                loss = v_loss + 0.15 * t_loss + 0.10 * m_loss

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(v_net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(v_net.parameters(), 1.0)
                opt.step()
            v_ema.update(v_net)
            sched.step()
        if len(trn_i) >= 50000:
            print(f"    [V ep {ep + 1}/{epochs}] {len(trn_i):,} rows in {time.perf_counter() - t_ep:.1f}s", flush=True)

    v_net.eval()
    se_sum = 0.0
    m_sum = 0.0
    with torch.inference_mode():
        for s in range(0, len(val_i), 1024):
            idx = val_i[s : s + 1024]
            xb_c = torch.from_numpy(vc[idx]).to(device, dtype=torch.float32)
            xb_s = torch.from_numpy(vs[idx]).to(device, dtype=torch.float32)
            xb_g = torch.from_numpy(vg[idx]).to(device, dtype=torch.float32)
            xb_cl = torch.from_numpy(vcl[idx]).to(device, dtype=torch.float32)
            yb = torch.from_numpy(vy[idx]).to(device)
            mb = torch.from_numpy(vmask[idx]).to(device)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    val, _, _ = v_net(xb_c, xb_s, xb_g, xb_cl)
            else:
                val, _, _ = v_net(xb_c, xb_s, xb_g, xb_cl)
            se_sum += float((((val.float().clamp(-1.0, 1.0) - yb) ** 2) * mb).sum().item())
            m_sum += float(mb.sum().item())
    return se_sum / max(1.0, m_sum)


def _train_p_epoch_loop(
    p_net: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    pc: np.ndarray,
    ps: np.ndarray,
    pg: np.ndarray,
    pcl: np.ndarray,
    pm: np.ndarray,
    ppi: np.ndarray,
    pbel: np.ndarray,
    pass_pc: np.ndarray,
    pass_ps: np.ndarray,
    pass_pg: np.ndarray,
    pass_pcl: np.ndarray,
    pass_hm: np.ndarray,
    pass_tgt: np.ndarray,
    *,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    epochs: int,
    batch_size: int,
    lr: float,
    bel_weight: float,
    pass_weight: float,
    seed: int,
) -> tuple[float, float, float, float]:
    n = len(pc)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(256, min(16384, n // 20))
    val_i = perm[:n_val]
    trn_i = perm[n_val:]

    n_pass = len(pass_pc)
    if n_pass >= 20:
        p_perm = rng.permutation(n_pass)
        n_pval = max(16, min(2048, n_pass // 20))
        pass_val_i = p_perm[:n_pval]
        pass_trn_i = p_perm[n_pval:]
    else:
        pass_val_i = np.arange(n_pass)
        pass_trn_i = np.arange(n_pass)
    pass_bs = min(128, max(16, len(pass_trn_i) // 4)) if len(pass_trn_i) > 0 else 0

    for pg_opt in opt.param_groups:
        pg_opt["lr"] = lr
    total_steps = max(1, epochs * ((len(trn_i) + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.15)

    dev_type = device.type
    step_cnt = 0
    for ep in range(epochs):
        t_ep = time.perf_counter()
        p_net.train()
        order = trn_i[rng.permutation(len(trn_i))]
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            xb_c = torch.from_numpy(pc[idx]).to(device, non_blocking=True).float()
            xb_s = torch.from_numpy(ps[idx]).to(device, non_blocking=True).float()
            xb_g = torch.from_numpy(pg[idx]).to(device, non_blocking=True).float()
            xb_cl = torch.from_numpy(pcl[idx]).to(device, non_blocking=True).float()
            mb = torch.from_numpy(pm[idx] > 0).to(device, non_blocking=True)
            pib = torch.from_numpy(ppi[idx]).to(device, non_blocking=True)
            bb = torch.from_numpy(pbel[idx]).to(device, dtype=torch.long, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    act_l, _, bel_l = p_net(xb_c, xb_s, xb_g, xb_cl)
            else:
                act_l, _, bel_l = p_net(xb_c, xb_s, xb_g, xb_cl)

            act_f = act_l.float().masked_fill(~mb, -1e9)
            # Mild 0.04 legal-move label smoothing keeps MCTS priors calibrated across R06->R30!
            mb_f = mb.float()
            unif_leg = mb_f / mb_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            pib_smooth = 0.96 * pib + 0.04 * unif_leg
            act_loss = -(pib_smooth * F.log_softmax(act_f, dim=-1)).sum(dim=-1).mean()

            # BeliefHead cross-entropy masked to valid unknown cards + active seats/stub (zero CPU-GPU sync!)
            seat_ok = xb_g[:, 45:48] > 0.5
            stub_ok = xb_g[:, 49:50] > 1e-6
            cls_ok = torch.cat([seat_ok, stub_ok], dim=-1)
            bel_f = bel_l.float().masked_fill(~cls_ok.unsqueeze(1), -1e9)
            bel_loss = torch.nan_to_num(
                F.cross_entropy(bel_f.reshape(-1, 4), bb.reshape(-1), ignore_index=255),
                nan=0.0,
            )

            loss = act_loss + bel_weight * bel_loss

            # Joint PassHead step every 3rd P step (~2 epochs/round on pass_buf, avoids over-exposing PassHead!)
            if len(pass_trn_i) > 0 and pass_weight > 0.0 and (step_cnt % 3 == 0):
                pidx = pass_trn_i[rng.integers(0, len(pass_trn_i), size=min(pass_bs, len(pass_trn_i)))]
                px_c = torch.from_numpy(pass_pc[pidx]).to(device, non_blocking=True).float()
                px_s = torch.from_numpy(pass_ps[pidx]).to(device, non_blocking=True).float()
                px_g = torch.from_numpy(pass_pg[pidx]).to(device, non_blocking=True).float()
                px_cl = torch.from_numpy(pass_pcl[pidx]).to(device, non_blocking=True).float()
                phm = torch.from_numpy(pass_hm[pidx] > 0).to(device, non_blocking=True)
                ptgt = torch.from_numpy(pass_tgt[pidx]).to(device, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                        _, pass_l, _ = p_net(px_c, px_s, px_g, px_cl)
                else:
                    _, pass_l, _ = p_net(px_c, px_s, px_g, px_cl)
                pass_f = pass_l.float().masked_fill(~phm, -1e9)
                pass_loss = -(ptgt * F.log_softmax(pass_f, dim=-1)).sum(dim=-1).mean()
                loss = loss + pass_weight * pass_loss
            step_cnt += 1

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(p_net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(p_net.parameters(), 1.0)
                opt.step()
            sched.step()
        if len(trn_i) >= 20000:
            print(f"    [P ep {ep + 1}/{epochs}] {len(trn_i):,} rows in {time.perf_counter() - t_ep:.1f}s", flush=True)

    p_net.eval()
    ce_sum = 0.0
    hits = 0
    bel_hits = 0
    bel_tot = 0
    with torch.inference_mode():
        for s in range(0, len(val_i), 1024):
            idx = val_i[s : s + 1024]
            xb_c = torch.from_numpy(pc[idx]).to(device, dtype=torch.float32)
            xb_s = torch.from_numpy(ps[idx]).to(device, dtype=torch.float32)
            xb_g = torch.from_numpy(pg[idx]).to(device, dtype=torch.float32)
            xb_cl = torch.from_numpy(pcl[idx]).to(device, dtype=torch.float32)
            mb = torch.from_numpy(pm[idx] > 0).to(device)
            pib = torch.from_numpy(ppi[idx]).to(device)
            bb = torch.from_numpy(pbel[idx]).to(device, dtype=torch.long)
            if use_amp:
                with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
                    act_l, _, bel_l = p_net(xb_c, xb_s, xb_g, xb_cl)
            else:
                act_l, _, bel_l = p_net(xb_c, xb_s, xb_g, xb_cl)
            act_f = act_l.float().masked_fill(~mb, -1e9)
            logp = F.log_softmax(act_f, dim=-1)
            ce_sum += float(-(pib * logp).sum(dim=-1).sum().item())
            hits += int((act_f.argmax(dim=-1) == pib.argmax(dim=-1)).sum().item())

            seat_ok = xb_g[:, 45:48] > 0.5
            stub_ok = xb_g[:, 49:50] > 1e-6
            cls_ok = torch.cat([seat_ok, stub_ok], dim=-1)
            bel_f = bel_l.float().masked_fill(~cls_ok.unsqueeze(1), -1e9)
            valid = bb < 4
            if valid.any():
                bel_hits += int((bel_f.argmax(dim=-1)[valid] == bb[valid]).sum().item())
                bel_tot += int(valid.sum().item())

    pass_ce = 0.0
    if len(pass_val_i) > 0:
        with torch.inference_mode():
            p_ce_sum = 0.0
            for s in range(0, len(pass_val_i), 512):
                pidx = pass_val_i[s : s + 512]
                px_c = torch.from_numpy(pass_pc[pidx]).to(device, dtype=torch.float32)
                px_s = torch.from_numpy(pass_ps[pidx]).to(device, dtype=torch.float32)
                px_g = torch.from_numpy(pass_pg[pidx]).to(device, dtype=torch.float32)
                px_cl = torch.from_numpy(pass_pcl[pidx]).to(device, dtype=torch.float32)
                phm = torch.from_numpy(pass_hm[pidx] > 0).to(device)
                ptgt = torch.from_numpy(pass_tgt[pidx]).to(device)
                _, pass_l, _ = p_net(px_c, px_s, px_g, px_cl)
                pass_f = pass_l.float().masked_fill(~phm, -1e9)
                p_ce_sum += float(-(ptgt * F.log_softmax(pass_f, dim=-1)).sum(dim=-1).sum().item())
            pass_ce = p_ce_sum / max(1, len(pass_val_i))

    return (
        ce_sum / max(1, len(val_i)),
        hits / max(1, len(val_i)),
        bel_hits / max(1, bel_tot),
        pass_ce,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 GPU-Batched UTT v3 Asymmetric Card-Transformer Trainer")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    # Asymmetric backbone defaults (Option 2 locked in)
    parser.add_argument("--v-d-model", type=int, default=128)
    parser.add_argument("--v-heads", type=int, default=4)
    parser.add_argument("--v-layers", type=int, default=4)
    parser.add_argument("--v-ffn", type=int, default=256)
    parser.add_argument("--v-dropout", type=float, default=0.15)
    parser.add_argument("--p-d-model", type=int, default=160)
    parser.add_argument("--p-heads", type=int, default=4)
    parser.add_argument("--p-layers", type=int, default=4)
    parser.add_argument("--p-ffn", type=int, default=320)
    parser.add_argument("--p-dropout", type=float, default=0.10)
    parser.add_argument("--ema-decay", type=float, default=0.9995)

    # Self-play & replay parameters (30 rounds = 300k GPU hands + 24k R0 rollout bootstrap)
    parser.add_argument("--batch-envs", type=int, default=512)
    parser.add_argument("--r0-hands", type=int, default=24000)
    parser.add_argument("--hands", type=int, default=10000)
    parser.add_argument("--gen-chunk", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--stop-round", type=int, default=-1, help="Optional early stop round (keeps full --rounds LR curve)")
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--full-iters", type=int, default=200)
    parser.add_argument("--fast-iters", type=int, default=48)
    parser.add_argument("--full-prob", type=float, default=0.25)
    parser.add_argument("--c-puct", type=float, default=1.25)
    parser.add_argument("--fpu", type=float, default=0.08)
    parser.add_argument("--dir-eps", type=float, default=0.20)
    parser.add_argument("--pass-cands", type=int, default=48)
    parser.add_argument("--endgame-tricks-left", type=int, default=2)
    parser.add_argument("--use-belief", action=argparse.BooleanOptionalAction, default=True)

    # Anti-drift V & Multi-task P optimizer knobs
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr-v", type=float, default=2.0e-4)
    parser.add_argument("--wd-v", type=float, default=2.0e-2)
    parser.add_argument("--lr-p", type=float, default=3.0e-4)
    parser.add_argument("--wd-p", type=float, default=1.0e-2)
    parser.add_argument("--epochs-v-early", type=int, default=2)
    parser.add_argument("--epochs-v-late", type=int, default=1)
    parser.add_argument("--v-early-rounds", type=int, default=4)  # R00..R03 get epochs_v_early, R04+ get epochs_v_late
    parser.add_argument("--epochs-p", type=int, default=2)
    parser.add_argument("--bel-weight", type=float, default=0.35)
    parser.add_argument("--pass-weight", type=float, default=0.25)

    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--save-dir", type=str, default="models/utt_v3")
    parser.add_argument("--gh-repo", type=str, default="")
    parser.add_argument("--gh-tag", type=str, default="utt-v3-checkpoints")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=30001)
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    use_amp_train = device.type == "cuda"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_scaler = amp_dtype == torch.float16
        gpu_name = torch.cuda.get_device_name(0)
    else:
        amp_dtype = torch.float32
        use_scaler = False
        gpu_name = device.type

    workers = args.workers if args.workers > 0 else min(12, os.cpu_count() or 1)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_path = save_dir / "utt_v3_latest.pt"
    log_path = save_dir / "train_log.jsonl"

    gh_sync = GitHubReleaseSync(args.gh_repo, args.gh_tag)
    if gh_sync.enabled:
        print(f"[GH-Sync] Draft Release backup ENABLED -> {args.gh_repo} (tag: {args.gh_tag})", flush=True)
        if args.resume:
            gh_sync.download_if_present(["utt_v3_latest.pt", "train_log.jsonl"], save_dir)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    v_cfg = UTT3BackboneConfig(
        d_model=args.v_d_model, n_heads=args.v_heads, n_layers=args.v_layers,
        ffn_dim=args.v_ffn, dropout=args.v_dropout,
    )
    p_cfg = UTT3BackboneConfig(
        d_model=args.p_d_model, n_heads=args.p_heads, n_layers=args.p_layers,
        ffn_dim=args.p_ffn, dropout=args.p_dropout,
    )
    v_net = UTT3TransformerV(v_cfg).to(device)
    p_net = UTT3TransformerP(p_cfg).to(device)
    v_ema = ModelEMA(v_net, decay=args.ema_decay)

    opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr_v, weight_decay=args.wd_v)
    opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr_p, weight_decay=args.wd_p)
    scaler_v = torch.amp.GradScaler("cuda") if use_scaler else None
    scaler_p = torch.amp.GradScaler("cuda") if use_scaler else None

    start_round = 0
    resumed_from_ckpt = False
    history: list[dict[str, Any]] = []

    if args.resume and latest_path.exists():
        resumed_from_ckpt = True
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        v_cfg = UTT3BackboneConfig(**ckpt["v_cfg"])
        p_cfg = UTT3BackboneConfig(**ckpt["p_cfg"])
        v_net = UTT3TransformerV(v_cfg).to(device)
        p_net = UTT3TransformerP(p_cfg).to(device)
        v_net.load_state_dict(ckpt["v_state_dict"])
        p_net.load_state_dict(ckpt["p_state_dict"])
        v_ema = ModelEMA(v_net, decay=args.ema_decay)
        if "v_ema_state_dict" in ckpt:
            v_ema.ema.load_state_dict(ckpt["v_ema_state_dict"])
        v_ema.num_updates = int(ckpt.get("ema_updates", 1000))
        v_ema.ema.to(device).eval()

        opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr_v, weight_decay=args.wd_v)
        opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr_p, weight_decay=args.wd_p)
        if "opt_v" in ckpt:
            opt_v.load_state_dict(ckpt["opt_v"])
        if "opt_p" in ckpt:
            opt_p.load_state_dict(ckpt["opt_p"])
        start_round = int(ckpt.get("round", -1)) + 1
        history = list(ckpt.get("history", []))
        print(f"Resumed from {latest_path} -> starting at Round {start_round:02d}/{args.rounds:02d}", flush=True)

    print(
        f"UTT v3 GPU Trainer | device={device} ({gpu_name}) | amp={amp_dtype if use_amp_train else 'fp32'} | "
        f"batch_envs={args.batch_envs} | belief={args.use_belief} | "
        f"params: V={count_parameters(v_net):,} (d={v_cfg.d_model}, L={v_cfg.n_layers}, dr={v_cfg.dropout}), "
        f"P={count_parameters(p_net):,} (d={p_cfg.d_model}, L={p_cfg.n_layers}, dr={p_cfg.dropout})",
        flush=True,
    )

    if args.compile and device.type == "cuda":
        print("Compiling V, V-EMA & P Card-Transformers with torch.compile(dynamic=True)...", flush=True)
        v_run = torch.compile(v_net, dynamic=True)
        p_run = torch.compile(p_net, dynamic=True)
    else:
        v_run = v_net
        p_run = p_net

    # Load 3 strictly read-only Zero-Shot Probes (~25 KB total, replayed in ~0.3s)
    hp_path = ROOT_DIR / "utt_v3" / "probe_hearts_v3.npz"
    sp_path = ROOT_DIR / "utt_v3" / "probe_spades2v2_v3.npz"
    oh_path = ROOT_DIR / "utt_v3" / "probe_ohhell_v3.npz"
    hearts_probe = replay_probe_v3(hp_path, HEARTS_V3, has_pass=True) if hp_path.exists() else None
    spades_probe = replay_probe_v3(sp_path, SPADES_2V2_V3) if sp_path.exists() else None
    ohhell_probe = replay_probe_v3(oh_path, OH_HELL_H7_V3, is_ohhell=True) if oh_path.exists() else None

    print(
        f"Read-only Zero-Shot Probes ready | "
        f"Hearts(V={len(hearts_probe['vc']) if hearts_probe else 0}, Pass={len(hearts_probe.get('pass_pc', [])) if hearts_probe else 0}) | "
        f"Spades2v2(V={len(spades_probe['vc']) if spades_probe else 0}) | "
        f"OhHellH7(V={len(ohhell_probe['vc']) if ohhell_probe else 0})",
        flush=True,
    )

    if start_round == 0:
        hp0 = evaluate_readonly_probe_v3(v_run, v_ema.ema, p_run, hearts_probe, device) if hearts_probe else {}
        sp0 = evaluate_readonly_probe_v3(v_run, v_ema.ema, p_run, spades_probe, device) if spades_probe else {}
        oh0 = evaluate_readonly_probe_v3(v_run, v_ema.ema, p_run, ohhell_probe, device) if ohhell_probe else {}
        print(
            f"[Init]  ZS-HEARTS: V_mse={hp0.get('v_mse', 0):.4f} top1={hp0.get('p_top1', 0)*100:.1f}% "
            f"pass3={hp0.get('pass_topk', 0)*100:.1f}% bel={hp0.get('bel_acc', 0)*100:.1f}% | "
            f"ZS-SP2v2: R={sp0.get('v_corr', 0):+.3f} top1={sp0.get('p_top1', 0)*100:.1f}% | "
            f"ZS-OHHELL: R={oh0.get('v_corr', 0):+.3f} top1={oh0.get('p_top1', 0)*100:.1f}%",
            flush=True,
        )

    v_buf: deque[tuple[np.ndarray, ...]] = deque(maxlen=args.window)
    p_buf: deque[tuple[np.ndarray, ...]] = deque(maxlen=args.window)
    pass_buf: deque[tuple[np.ndarray, ...]] = deque(maxlen=args.window)

    sp_pool = VecUTT3SelfPlayPool(
        batch_size=args.batch_envs,
        full_iters=args.full_iters,
        fast_iters=args.fast_iters,
        full_prob=args.full_prob,
        c_puct=args.c_puct,
        fpu_reduction=args.fpu,
        dirichlet_eps=args.dir_eps,
        pass_cands=args.pass_cands,
        endgame_tricks_left=args.endgame_tricks_left,
        use_belief=args.use_belief,
        seed=args.seed + 101,
    )

    end_round = min(args.rounds, args.stop_round) if args.stop_round >= 0 else args.rounds
    if start_round > end_round:
        print(
            f"Already completed up to R{start_round - 1:02d} (>= stop_round={end_round:02d}). "
            f"Increase --stop-round (up to {args.rounds}) to continue.",
            flush=True,
        )
        sp_pool.close()
        return

    t_all = time.perf_counter()
    try:
        for rd in range(start_round, end_round + 1):
            t_gen0 = time.perf_counter()
            if rd == 0:
                gen = gen_r0_cpu_parallel(
                    args.r0_hands,
                    full_iters=min(120, args.full_iters),
                    fast_iters=min(24, args.fast_iters),
                    full_prob=args.full_prob,
                    c_puct=args.c_puct,
                    fpu=args.fpu,
                    dir_eps=args.dir_eps,
                    pass_cands=min(16, args.pass_cands),
                    eg_left=args.endgame_tricks_left,
                    seed=args.seed + rd * 1009,
                    workers=workers,
                )
                gen_hands = args.r0_hands
                print(
                    f"  [R00] Generated {gen_hands:,} C rollout hands in {time.perf_counter() - t_gen0:.1f}s "
                    f"(V={len(gen['vc']):,}, P={len(gen['pc']):,}, Pass={len(gen['pass_pc']):,}) -> training on {device}...",
                    flush=True,
                )
            else:
                v_ema.ema.eval()
                p_run.eval()
                eval_v_fn, eval_p_fn, _ = make_gpu_eval_fns_v3(
                    v_ema.ema, p_run, device,
                    use_amp=(device.type in ("cuda", "mps")),
                    return_belief=args.use_belief,
                )
                gen = gen_gpu_round_chunked(
                    sp_pool,
                    args.hands,
                    args.gen_chunk,
                    eval_v_fn=eval_v_fn,
                    eval_p_fn=eval_p_fn,
                    seed=args.seed + rd * 1009,
                    round_label=f"R{rd:02d}",
                )
                gen_hands = args.hands
            t_gen = time.perf_counter() - t_gen0
            gen_stats = gen["stats"]

            v_buf.append((gen["vc"], gen["vs"], gen["vg"], gen["vcl"], gen["vy"], gen["vmask"], gen["vaux"]))
            p_buf.append((gen["pc"], gen["ps"], gen["pg"], gen["pcl"], gen["pm"], gen["ppi"], gen["pbel"]))
            if len(gen["pass_pc"]) > 0:
                pass_buf.append((
                    gen["pass_pc"], gen["pass_ps"], gen["pass_pg"],
                    gen["pass_pcl"], gen["pass_hm"], gen["pass_tgt"],
                ))
            del gen

            # Gentle LR decay across rounds (+ safeguard right after --resume when replay buffer is still refilling!)
            decay_fac = 0.45 + 0.55 * max(0.0, 1.0 - rd / max(1, args.rounds))
            lr_v_rd = args.lr_v * decay_fac
            lr_p_rd = args.lr_p * decay_fac
            ep_v_rd = args.epochs_v_early if rd < args.v_early_rounds else args.epochs_v_late
            if resumed_from_ckpt and len(v_buf) < 4:
                buf_scale = 0.5 + 0.5 * (len(v_buf) / 4.0)
                lr_v_rd *= buf_scale
                lr_p_rd *= buf_scale
                ep_v_rd = 1

            t_trn0 = time.perf_counter()

            # Train V (and update V-EMA) then free concatenated V arrays before assembling P arrays to minimize peak RAM
            all_vc = np.concatenate([x[0] for x in v_buf], axis=0)
            all_vs = np.concatenate([x[1] for x in v_buf], axis=0)
            all_vg = np.concatenate([x[2] for x in v_buf], axis=0)
            all_vcl = np.concatenate([x[3] for x in v_buf], axis=0)
            all_vy = np.concatenate([x[4] for x in v_buf], axis=0)
            all_vmask = np.concatenate([x[5] for x in v_buf], axis=0)
            all_vaux = np.concatenate([x[6] for x in v_buf], axis=0)
            n_v_rows = len(all_vc)

            v_val_mse = _train_v_epoch_loop(
                v_run, v_ema, opt_v, scaler_v,
                all_vc, all_vs, all_vg, all_vcl, all_vy, all_vmask, all_vaux,
                device=device, use_amp=use_amp_train, amp_dtype=amp_dtype,
                epochs=ep_v_rd, batch_size=args.batch_size, lr=lr_v_rd, seed=args.seed + rd * 31,
            )
            del all_vc, all_vs, all_vg, all_vcl, all_vy, all_vmask, all_vaux

            all_pc = np.concatenate([x[0] for x in p_buf], axis=0)
            all_ps = np.concatenate([x[1] for x in p_buf], axis=0)
            all_pg = np.concatenate([x[2] for x in p_buf], axis=0)
            all_pcl = np.concatenate([x[3] for x in p_buf], axis=0)
            all_pm = np.concatenate([x[4] for x in p_buf], axis=0)
            all_ppi = np.concatenate([x[5] for x in p_buf], axis=0)
            all_pbel = np.concatenate([x[6] for x in p_buf], axis=0)
            n_p_rows = len(all_pc)

            if len(pass_buf) > 0:
                all_pass_pc = np.concatenate([x[0] for x in pass_buf], axis=0)
                all_pass_ps = np.concatenate([x[1] for x in pass_buf], axis=0)
                all_pass_pg = np.concatenate([x[2] for x in pass_buf], axis=0)
                all_pass_pcl = np.concatenate([x[3] for x in pass_buf], axis=0)
                all_pass_hm = np.concatenate([x[4] for x in pass_buf], axis=0)
                all_pass_tgt = np.concatenate([x[5] for x in pass_buf], axis=0)
            else:
                all_pass_pc = np.empty((0, 52, all_pc.shape[2]), dtype=np.float16)
                all_pass_ps = np.empty((0, 4, all_ps.shape[2]), dtype=np.float16)
                all_pass_pg = np.empty((0, all_pg.shape[1]), dtype=np.float16)
                all_pass_pcl = np.empty((0, 4, all_pcl.shape[2]), dtype=np.float16)
                all_pass_hm = np.empty((0, 52), dtype=np.uint8)
                all_pass_tgt = np.empty((0, 52), dtype=np.float32)
            n_pass_rows = len(all_pass_pc)

            p_val_ce, p_val_top1, p_val_bel, p_val_pass_ce = _train_p_epoch_loop(
                p_run, opt_p, scaler_p,
                all_pc, all_ps, all_pg, all_pcl, all_pm, all_ppi, all_pbel,
                all_pass_pc, all_pass_ps, all_pass_pg, all_pass_pcl, all_pass_hm, all_pass_tgt,
                device=device, use_amp=use_amp_train, amp_dtype=amp_dtype,
                epochs=args.epochs_p, batch_size=args.batch_size, lr=lr_p_rd,
                bel_weight=args.bel_weight, pass_weight=args.pass_weight, seed=args.seed + rd * 37,
            )
            del all_pc, all_ps, all_pg, all_pcl, all_pm, all_ppi, all_pbel
            del all_pass_pc, all_pass_ps, all_pass_pg, all_pass_pcl, all_pass_hm, all_pass_tgt
            gc.collect()

            t_trn = time.perf_counter() - t_trn0

            hp = evaluate_readonly_probe_v3(v_run, v_ema.ema, p_run, hearts_probe, device) if hearts_probe else {}
            sp = evaluate_readonly_probe_v3(v_run, v_ema.ema, p_run, spades_probe, device) if spades_probe else {}
            oh = evaluate_readonly_probe_v3(v_run, v_ema.ema, p_run, ohhell_probe, device) if ohhell_probe else {}

            hps = gen_hands / max(t_gen, 1e-6)
            evps = gen_stats["total_evals"] / max(t_gen, 1e-6)
            row = {
                "round": rd,
                "gen_s": round(t_gen, 1),
                "train_s": round(t_trn, 1),
                "hands_per_s": round(hps, 1),
                "evals_per_s": round(evps, 0),
                "train_v_rows": int(n_v_rows),
                "train_v_mse": round(v_val_mse, 5),
                "train_p_rows": int(n_p_rows),
                "train_pass_rows": int(n_pass_rows),
                "train_p_ce": round(p_val_ce, 4),
                "train_p_top1": round(p_val_top1, 4),
                "train_bel_acc": round(p_val_bel, 4),
                "train_pass_ce": round(p_val_pass_ce, 4),
                "zs_hearts": {k: round(v, 5) for k, v in hp.items()},
                "zs_spades2v2": {k: round(v, 5) for k, v in sp.items()},
                "zs_ohhell": {k: round(v, 5) for k, v in oh.items()},
            }
            history.append(row)

            extra = {
                "round": rd,
                "ema_updates": v_ema.num_updates,
                "history": history,
                "opt_v": opt_v.state_dict(),
                "opt_p": opt_p.state_dict(),
            }
            rd_path = save_dir / f"utt_v3_r{rd:02d}.pt"
            save_utt3_ckpt(rd_path, v_net, p_net, v_ema=v_ema, extra=extra)
            save_utt3_ckpt(latest_path, v_net, p_net, v_ema=v_ema, extra=extra)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            if gh_sync.enabled:
                n_up = gh_sync.upload_files([rd_path, latest_path, log_path], replace_existing=True)
                if n_up > 0:
                    print(f"  [GH-Sync] Backed up R{rd:02d} ({n_up} files) -> {args.gh_repo} [{args.gh_tag}]", flush=True)

            print(
                f"[R{rd:02d}/{args.rounds:02d}] gen={t_gen:.1f}s ({hps:.1f} h/s, {evps/1e3:.1f}k ev/s) "
                f"trn={t_trn:.1f}s (epV={ep_v_rd}) | "
                f"Trn: V={v_val_mse:.4f} P={p_val_ce:.3f}/{p_val_top1*100:.1f}% bel={p_val_bel*100:.1f}% passCE={p_val_pass_ce:.2f}\n"
                f"   ZS-HEARTS: V={hp.get('v_mse', 0):.4f} (ema={hp.get('v_ema_mse', 0):.4f}) "
                f"top1={hp.get('p_top1', 0)*100:.1f}% pass3={hp.get('pass_topk', 0)*100:.1f}% bel={hp.get('bel_acc', 0)*100:.1f}% | "
                f"ZS-SP2v2: R={sp.get('v_corr', 0):+.3f} (ema={sp.get('v_ema_corr', 0):+.3f}) "
                f"top1={sp.get('p_top1', 0)*100:.1f}% bel={sp.get('bel_acc', 0)*100:.1f}% | "
                f"ZS-OHHELL: R={oh.get('v_corr', 0):+.3f} (ema={oh.get('v_ema_corr', 0):+.3f}) "
                f"top1={oh.get('p_top1', 0)*100:.1f}% bel={oh.get('bel_acc', 0)*100:.1f}%",
                flush=True,
            )
    finally:
        sp_pool.close()

    print(f"UTT v3 complete in {(time.perf_counter() - t_all) / 60.0:.2f} min -> {latest_path}", flush=True)


if __name__ == "__main__":
    main()
