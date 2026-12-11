"""UTT v6 Full GPU Self-Play Trainer (14.12M Transformer V + 9.90M Transformer P + Fast C Max^n(4)).

Next-generation universal trick-taking foundation built on our 1M-state bake-off winner:
  - V (14.12M): d=384, L=8, h=8, ffn=768, 11-relation Same-Past-Trick, 51-bin unbiased HL-Gauss [-1.08, +1.08]
  - P ( 9.90M): d=320, L=8, h=8, ffn=640, 11-relation Same-Past-Trick, Play + Pass + Bid + Belief heads
  - Fast C Self-Play Pool (VecUTT6SelfPlayPool):
      * 530x faster C Max^n(4) exact endgame search inside self-play (last 4 tricks solved optimally!)
      * 3-Tier V Targets: exact 1-world Max^n(4) in endgame (vq_valid==2), KataGo Q_root blend in midgame
        full-search (vq_valid==1), and exact-endgame hand outcome z on fast-search plies (vq_valid==0).
  - Round 0 Smart Bootstrap (~4 min on L4):
      * Warm-starts V straight from our bake-off champion (utt_v6_bakeoff_scaled_14m_tf.pt, already 0.690!)
      * Fast 32k-hand behavioral + exact-belief bootstrap for P from P1_R09 so Round 1 starts at/above
        P1_R09 strength instead of wasting hours climbing from random noise.
      * After Round 0, P1_R09 is discarded completely — R01..R30 are 100% pure UTT v6 self-play!
  - Seamless multi-session auto-resume + GitHub Draft Release sync (`utt-v6-checkpoints`).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utt_v4.build_probes import replay_probe_v4
from utt_v4.c_backend import (
    TrickRulesV4C,
    UTT4_CL_DIM,
    UTT4_MAX_BIDS,
    UTT4_MAX_CLAUSES,
    UTT4_PC_DIM,
    UTT4_PG_DIM,
    UTT4_PS_DIM,
    VecUTT4Env,
)
from utt_v4.gh_release_sync import GitHubReleaseSync
from utt_v4.rules import (
    CLAUSE_CONTRACT_EXACT,
    CLAUSE_CONTRACT_MIN,
    CUSTOM_COMBO_PARITY_V4,
    HEARTS_V4,
    OH_HELL_H7_V4,
    SPADES_2V2_V4,
    TrickRulesV4,
    sample_training_rules_v4,
)
from utt_v4.transformer import ModelEMA, UTT4BackboneConfig, count_parameters, load_utt4_ckpt
from utt_v5.model import hl_gauss_target_v5
from utt_v5.train_utt_v5_ptie import sample_plackett_luce_np
from utt_v6.archs import TransformerVContender
from utt_v6.rules_v6 import sample_training_rules_v6
from utt_v6.bakeoff_v6_l4 import (
    _p_forward_bid,
    _p_forward_pass,
    _p_forward_play,
    build_eval_suite,
    evaluate_v_model,
)
from utt_v6.c_teacher import VecUTT6SelfPlayPool
from utt_v6.v6_pair import (
    DEFAULT_V6_P_CFG,
    DEFAULT_V6_V_CFG,
    UTT6TransformerP,
    make_gpu_eval_fns_v6,
    save_utt6_ckpt,
)


# ---------------------------------------------------------------------------
# Compact Float16 Chunk Packaging for Replay Window (cuts RAM 2x!)
# ---------------------------------------------------------------------------

def _pack_v_chunk(res: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "vc": res["vc"].astype(np.float16),
        "vs": res["vs"].astype(np.float16),
        "vg": res["vg"].astype(np.float16),
        "vcl": res["vcl"].astype(np.float16),
        "vy": res["vy"].astype(np.float32),
        "vmask": res["vmask"].astype(np.float32),
        "vaux": res["vaux"].astype(np.float16),
        "vq": res["vq"].astype(np.float32),
        "vq_valid": res["vq_valid"].astype(np.float32),
    }


def _pack_p_chunk(res: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "pc": res["pc"].astype(np.float16),
        "ps": res["ps"].astype(np.float16),
        "pg": res["pg"].astype(np.float16),
        "pcl": res["pcl"].astype(np.float16),
        "pm": res["pm"].astype(np.uint8),
        "ppi": res["ppi"].astype(np.float32),
        "pbel": res["pbel"].astype(np.uint8),
    }


def _pack_pass_chunk(res: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "pc": res["pass_pc"].astype(np.float16),
        "ps": res["pass_ps"].astype(np.float16),
        "pg": res["pass_pg"].astype(np.float16),
        "pcl": res["pass_pcl"].astype(np.float16),
        "hm": res["pass_hm"].astype(np.uint8),
        "tgt": res["pass_tgt"].astype(np.float32),
    }


def _pack_bid_chunk(res: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "pc": res["bid_pc"].astype(np.float16),
        "ps": res["bid_ps"].astype(np.float16),
        "pg": res["bid_pg"].astype(np.float16),
        "pcl": res["bid_pcl"].astype(np.float16),
        "mask": res["bid_mask"].astype(np.uint8),
        "tgt": res["bid_tgt"].astype(np.int32),
    }


def _concat_dicts(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    non_empty = [d for d in items if len(next(iter(d.values()))) > 0]
    if not non_empty:
        return items[0] if items else {}
    return {k: np.concatenate([d[k] for d in non_empty], axis=0) for k in non_empty[0]}


# ---------------------------------------------------------------------------
# Round 0 Smart P Bootstrap from P1_R09 (~3-4 min on L4 -> strong Day-1 priors!)
# ---------------------------------------------------------------------------

def _generate_r0_p_bootstrap_batch(
    rules_list: list[TrickRulesV4],
    p_ref: nn.Module,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fast batched N=0 P1_R09 rollout collecting Play KL + exact Belief + Pass KL + Bid KL for P bootstrap."""
    m = len(rules_list)
    env = VecUTT4Env(m)
    env.reset_random(rules_list, seed=int(rng.integers(1, 2**31 - 1)))
    state_sz = env._sz

    pass_pc, pass_ps, pass_pg, pass_pcl, pass_hm, pass_tgt = [], [], [], [], [], []
    bid_pc, bid_ps, bid_pg, bid_pcl, bid_mask, bid_tgt = [], [], [], [], [], []

    # 1. Passing
    pass_groups: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(rules_list):
        if int(r.pass_count) > 0 and int(r.pass_direction) != 0:
            pass_groups.setdefault((int(r.pass_count), int(r.num_players)), []).append(i)
    for (kp, _), idxs in pass_groups.items():
        ep = VecUTT4Env(len(idxs))
        for pos, i in enumerate(idxs):
            ep._buf[pos * state_sz : (pos + 1) * state_sz] = env._buf[i * state_sz : (i + 1) * state_sz]
        pass_queues: dict[tuple[int, int], list[int]] = {}
        while True:
            masks, players, phases, _, _, _ = ep.get_meta()
            if not (phases == 1).any():
                break
            need_pos = [pos for pos in range(len(idxs)) if phases[pos] == 1 and (pos, int(players[pos])) not in pass_queues]
            if need_pos:
                pc, ps, pg, pcl, pm, _ = ep.encode_p()
                pl = _p_forward_pass(p_ref, pc[need_pos], ps[need_pos], pg[need_pos], pcl[need_pos], dev, use_amp, amp_dtype)
                for j, pos in enumerate(need_pos):
                    chosen, _ = sample_plackett_luce_np(pl[j], pm[pos], kp, 0.35, rng)
                    pass_queues[(pos, int(players[pos]))] = list(chosen)
                    # Soft PassHead target over legal hand cards
                    hm_row = pm[pos] > 0
                    z = np.where(hm_row, pl[j].astype(np.float64), -1e9)
                    z -= z.max()
                    pr = np.where(hm_row, np.exp(z), 0.0)
                    pr /= max(float(pr.sum()), 1e-12)
                    pass_pc.append(pc[pos].astype(np.float16))
                    pass_ps.append(ps[pos].astype(np.float16))
                    pass_pg.append(pg[pos].astype(np.float16))
                    pass_pcl.append(pcl[pos].astype(np.float16))
                    pass_hm.append(pm[pos].copy())
                    pass_tgt.append(pr.astype(np.float32))
            acts = np.zeros(len(idxs), dtype=np.int32)
            for pos in range(len(idxs)):
                if phases[pos] == 1:
                    acts[pos] = pass_queues[(pos, int(players[pos]))].pop(0)
            ep.step(acts)
        for pos, i in enumerate(idxs):
            env._buf[i * state_sz : (i + 1) * state_sz] = ep._buf[pos * state_sz : (pos + 1) * state_sz]

    # 2. Sequential Bidding
    need_bid = [
        i for i in range(m)
        if any(cl.type in (CLAUSE_CONTRACT_EXACT, CLAUSE_CONTRACT_MIN) for cl in rules_list[i].clauses)
    ]
    if need_bid:
        _, play_leaders, _, _, _, _ = env.get_meta()
        post_hands: dict[int, list[list[int]]] = {}
        for i in need_bid:
            np_i = int(rules_list[i].num_players)
            post_hands[i] = [[c for c in range(52) if (int(env.get_obs(i, s).my_hand) >> c) & 1] for s in range(np_i)]
        bids_mat = [[-1, -1, -1, -1] for _ in range(m)]
        for b_seat in range(4):
            active_b = [i for i in need_bid if b_seat < int(rules_list[i].num_players)]
            if not active_b:
                continue
            e_tmp = VecUTT4Env(len(active_b))
            rot_deals, rot_rules = [], []
            for i in active_b:
                r = rules_list[i]
                np_i = int(r.num_players)
                rd_i = [post_hands[i][(b_seat + off) % np_i] for off in range(np_i)]
                rb_i = tuple(bids_mat[i][(b_seat + off) % np_i] if off < np_i else -1 for off in range(4))
                rot_deals.append(rd_i)
                rot_rules.append(
                    replace(r, pass_count=0, pass_direction=0, forced_opening_card=-1, bids=rb_i).normalized()
                )
            e_tmp.reset_from_hands(rot_rules, rot_deals, starters=[0] * len(active_b))
            pc_b, ps_b, pg_b, pcl_b, _, _ = e_tmp.encode_p()
            for pos, i in enumerate(active_b):
                np_i = int(rules_list[i].num_players)
                cp_rel = (int(play_leaders[i]) - b_seat) % np_i
                pg_b[pos, 59:63] = 0.0
                pg_b[pos, 59 + cp_rel] = 1.0
            bl = _p_forward_bid(p_ref, pc_b, ps_b, pg_b, pcl_b, dev, use_amp, amp_dtype)
            for pos, i in enumerate(active_b):
                r = rules_list[i]
                hs_i, np_i = int(r.hand_size), int(r.num_players)
                prev_sum = sum(bids_mat[i][:b_seat])
                bmask = np.zeros(UTT4_MAX_BIDS, dtype=np.uint8)
                for b_val in range(hs_i + 1):
                    if not (r.screw_dealer and b_seat == np_i - 1 and (prev_sum + b_val == hs_i)):
                        bmask[b_val] = 1
                leg_b = np.flatnonzero(bmask)
                z = bl[pos, leg_b].astype(np.float64) / 0.35
                z -= z.max()
                pr = np.exp(z)
                pr /= pr.sum()
                pick = int(leg_b[int(rng.choice(len(leg_b), p=pr))])
                bids_mat[i][b_seat] = pick
                # Record argmax P1_R09 bid target
                best_b = int(leg_b[int(np.argmax(bl[pos, leg_b]))])
                bid_pc.append(pc_b[pos].astype(np.float16))
                bid_ps.append(ps_b[pos].astype(np.float16))
                bid_pg.append(pg_b[pos].astype(np.float16))
                bid_pcl.append(pcl_b[pos].astype(np.float16))
                bid_mask.append(bmask)
                bid_tgt.append(best_b)
        for i in need_bid:
            rc_view = TrickRulesV4C.from_buffer(env._buf, i * state_sz)
            for s_idx in range(4):
                rc_view.bids[s_idx] = int(bids_mat[i][s_idx])
            rules_list[i] = replace(rules_list[i], bids=tuple(bids_mat[i])).normalized()

    # 3. Play (subsample ~35% of non-forced moves -> ~10 states/hand -> 32k hands = ~320k crisp P+Belief states!)
    p_pc, p_ps, p_pg, p_pcl, p_pm, p_ppi, p_bel = [], [], [], [], [], [], []
    inv_t = 1.0 / 0.35
    while True:
        masks, _, _, done, _, _ = env.get_meta()
        if done.all():
            break
        active_i = np.flatnonzero(done == 0)
        pc, ps, pg, pcl, pm, bel = env.encode_p()
        al = _p_forward_play(p_ref, pc[active_i], ps[active_i], pg[active_i], pcl[active_i], dev, use_amp, amp_dtype)

        act_masks = masks[active_i] > 0
        # Soft teacher probs (temp=0.75 for rich dark knowledge!)
        z_t = np.where(act_masks, al.astype(np.float64) / 0.75, -1e9)
        z_t -= z_t.max(axis=-1, keepdims=True)
        pr_t = np.where(act_masks, np.exp(z_t), 0.0)
        pr_t /= np.maximum(pr_t.sum(axis=-1, keepdims=True), 1e-12)

        lcnt = act_masks.sum(axis=-1)
        keep_loc = (lcnt > 1) & (rng.random(len(active_i)) < 0.35)
        if keep_loc.any():
            ki = active_i[keep_loc]
            p_pc.append(pc[ki].astype(np.float16))
            p_ps.append(ps[ki].astype(np.float16))
            p_pg.append(pg[ki].astype(np.float16))
            p_pcl.append(pcl[ki].astype(np.float16))
            p_pm.append(pm[ki].astype(np.uint8))
            p_ppi.append(pr_t[keep_loc].astype(np.float32))
            p_bel.append(bel[ki].astype(np.uint8))

        # Step with vectorized Gumbel-max
        u = rng.uniform(1e-7, 1.0 - 1e-7, size=al.shape)
        gumbel = -np.log(-np.log(u))
        scores = np.where(act_masks, al.astype(np.float64) * inv_t + gumbel, -1e30)
        acts = np.zeros(m, dtype=np.int32)
        acts[active_i] = np.argmax(scores, axis=-1).astype(np.int32)
        env.step(acts)

    p_dict = {
        "pc": np.concatenate(p_pc, axis=0) if p_pc else np.empty((0, 52, UTT4_PC_DIM), np.float16),
        "ps": np.concatenate(p_ps, axis=0) if p_ps else np.empty((0, 4, UTT4_PS_DIM), np.float16),
        "pg": np.concatenate(p_pg, axis=0) if p_pg else np.empty((0, UTT4_PG_DIM), np.float16),
        "pcl": np.concatenate(p_pcl, axis=0) if p_pcl else np.empty((0, UTT4_MAX_CLAUSES, UTT4_CL_DIM), np.float16),
        "pm": np.concatenate(p_pm, axis=0) if p_pm else np.empty((0, 52), np.uint8),
        "ppi": np.concatenate(p_ppi, axis=0) if p_ppi else np.empty((0, 52), np.float32),
        "pbel": np.concatenate(p_bel, axis=0) if p_bel else np.empty((0, 52), np.uint8),
    }
    pass_dict = {
        "pc": np.stack(pass_pc, axis=0) if pass_pc else np.empty((0, 52, UTT4_PC_DIM), np.float16),
        "ps": np.stack(pass_ps, axis=0) if pass_ps else np.empty((0, 4, UTT4_PS_DIM), np.float16),
        "pg": np.stack(pass_pg, axis=0) if pass_pg else np.empty((0, UTT4_PG_DIM), np.float16),
        "pcl": np.stack(pass_pcl, axis=0) if pass_pcl else np.empty((0, UTT4_MAX_CLAUSES, UTT4_CL_DIM), np.float16),
        "hm": np.stack(pass_hm, axis=0) if pass_hm else np.empty((0, 52), np.uint8),
        "tgt": np.stack(pass_tgt, axis=0) if pass_tgt else np.empty((0, 52), np.float32),
    }
    bid_dict = {
        "pc": np.stack(bid_pc, axis=0) if bid_pc else np.empty((0, 52, UTT4_PC_DIM), np.float16),
        "ps": np.stack(bid_ps, axis=0) if bid_ps else np.empty((0, 4, UTT4_PS_DIM), np.float16),
        "pg": np.stack(bid_pg, axis=0) if bid_pg else np.empty((0, UTT4_PG_DIM), np.float16),
        "pcl": np.stack(bid_pcl, axis=0) if bid_pcl else np.empty((0, UTT4_MAX_CLAUSES, UTT4_CL_DIM), np.float16),
        "mask": np.stack(bid_mask, axis=0) if bid_mask else np.empty((0, UTT4_MAX_BIDS), np.uint8),
        "tgt": np.asarray(bid_tgt, dtype=np.int32) if bid_tgt else np.empty((0,), np.int32),
    }
    return p_dict, pass_dict, bid_dict


def run_r0_p_bootstrap(
    p_net: UTT6TransformerP,
    p_train_mod: nn.Module,
    p_ema: ModelEMA,
    opt_p: torch.optim.Optimizer,
    p1_ckpt_path: Path,
    n_hands: int,
    batch_hands: int,
    bs: int,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    seed: int,
) -> dict[str, float]:
    """Fast Round-0 bootstrap of P (9.90M) from P1_R09 so Round 1 starts with strong Play/Pass/Bid/Belief priors."""
    t0 = time.perf_counter()
    _, p_ref, _ = load_utt4_ckpt(p1_ckpt_path, device=dev, use_ema=True)
    p_ref.eval()
    rng = np.random.default_rng(seed)

    p_parts, pass_parts, bid_parts = [], [], []
    done_h = 0
    while done_h < n_hands:
        nh = min(batch_hands, n_hands - done_h)
        rules = [sample_training_rules_v4(rng) for _ in range(nh)]
        pd, psd, bd = _generate_r0_p_bootstrap_batch(rules, p_ref, dev, use_amp, amp_dtype, rng)
        p_parts.append(pd)
        pass_parts.append(psd)
        bid_parts.append(bd)
        done_h += nh
    del p_ref
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    p_all = _concat_dicts(p_parts)
    pass_all = _concat_dicts(pass_parts)
    bid_all = _concat_dicts(bid_parts)
    gen_s = time.perf_counter() - t0
    print(
        f"  [R00 P-Bootstrap] Generated {n_hands:,}h in {gen_s:.1f}s -> "
        f"P={len(p_all['ppi']):,}, Pass={len(pass_all['tgt']):,}, Bid={len(bid_all['tgt']):,}",
        flush=True,
    )

    stats = train_p_epoch(
        p_net, p_train_mod, p_ema, opt_p,
        p_all, pass_all, bid_all,
        dev, use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
        batch_size=bs, epochs=2, lr=4e-4, label_smooth=0.02, bid_every=3,
        rng=rng, warmup_cosine=True,
    )
    # Sync EMA cleanly to bootstrapped P weights at end of Round 0
    p_ema.ema.load_state_dict(p_net.state_dict())
    p_ema.num_updates = 200
    stats["r0_sec"] = round(time.perf_counter() - t0, 1)
    return stats


# ---------------------------------------------------------------------------
# V & P Training Loops (51-bin Unbiased HL-Gauss + 3-Tier Exact/Q_root/z Targets!)
# ---------------------------------------------------------------------------

def train_v_epoch(
    v_net: TransformerVContender,
    v_train_mod: nn.Module,
    v_ema: ModelEMA,
    opt_v: torch.optim.Optimizer,
    v_data: dict[str, np.ndarray],
    dev: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    batch_size: int,
    lr: float,
    alpha_q: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    v_net.train()
    for pg in opt_v.param_groups:
        pg["lr"] = lr

    n = len(v_data["vy"])
    if n < 16:
        return {"v_ce": 0.0, "v_mse": 0.0, "exact_frac": 0.0}

    edges = v_net.bin_edges.to(dev)
    hl_sigma = float(v_net.hl_sigma)
    cls_idx = torch.arange(14, device=dev).view(1, 1, 14)

    perm = rng.permutation(n)
    tot_ce = 0.0
    tot_mse = 0.0
    steps = 0
    t0 = time.perf_counter()

    for s in range(0, n, batch_size):
        idx = perm[s : s + batch_size]
        if len(idx) < 16:
            continue
        xc = torch.from_numpy(v_data["vc"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        xs = torch.from_numpy(v_data["vs"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        xg = torch.from_numpy(v_data["vg"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        xcl = torch.from_numpy(v_data["vcl"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        vy = torch.from_numpy(v_data["vy"][idx]).to(dev, non_blocking=True)
        vm = torch.from_numpy(v_data["vmask"][idx]).to(dev, non_blocking=True)
        va = torch.from_numpy(v_data["vaux"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
        vq = torch.from_numpy(v_data["vq"][idx]).to(dev, non_blocking=True)
        vqv = torch.from_numpy(v_data["vq_valid"][idx]).to(dev, non_blocking=True)

        # 3-Tier V Target:
        #   vqv >= 1.5 -> 100% exact 1-world Max^n(4) ground truth (vq)
        #   0.5 < vqv < 1.5 -> KataGo Q_root blend: (1 - alpha_q) * vy + alpha_q * vq
        #   vqv <= 0.5 -> hand outcome vy (z)
        is_exact = (vqv >= 1.5).unsqueeze(-1)
        is_qroot = ((vqv > 0.5) & (vqv < 1.5)).unsqueeze(-1)
        y_blend = torch.where(is_qroot, (1.0 - alpha_q) * vy + alpha_q * vq, vy)
        y_tgt = torch.where(is_exact, vq, y_blend)

        opt_v.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                v_exp, v_log, t_log, c_log, m_log = v_train_mod(xc, xs, xg, xcl)
        else:
            v_exp, v_log, t_log, c_log, m_log = v_train_mod(xc, xs, xg, xcl)

        v_exp = v_exp.float()
        v_log = v_log.float()
        t_log = t_log.float()
        c_log = c_log.float()
        m_log = m_log.float()

        tgt_p = hl_gauss_target_v5(y_tgt, edges, sigma=hl_sigma)
        vm_den = vm.sum().clamp_min(1.0)
        loss_v = (-(tgt_p * F.log_softmax(v_log, dim=-1)).sum(dim=-1) * vm).sum() / vm_den

        tw = va[:, :4].long().clamp(0, 13)
        hs = va[:, 5:6].long()
        t_log_m = t_log.masked_fill(cls_idx > hs.unsqueeze(-1), -1e9)
        ce_t = F.cross_entropy(t_log_m.reshape(-1, 14), tw.reshape(-1), reduction="none").view(-1, 4)
        loss_t = (ce_t * vm).sum() / vm_den

        cl_act = va[:, 6:10].unsqueeze(1) * vm.unsqueeze(-1)
        cl_tgt = va[:, 10:26].view(-1, 4, 4)
        loss_c = (
            F.binary_cross_entropy_with_logits(c_log, cl_tgt, reduction="none") * cl_act
        ).sum() / cl_act.sum().clamp_min(1.0)
        loss_m = F.binary_cross_entropy_with_logits(m_log.squeeze(-1), va[:, 4])

        loss = loss_v + 0.20 * loss_t + 0.20 * loss_c + 0.05 * loss_m

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt_v)
            nn.utils.clip_grad_norm_(v_net.parameters(), 1.0)
            scaler.step(opt_v)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(v_net.parameters(), 1.0)
            opt_v.step()

        v_ema.update(v_net)
        with torch.no_grad():
            tot_ce += float(loss_v.item())
            tot_mse += float((((v_exp - y_tgt) ** 2) * vm).sum().item() / vm_den.item())
        steps += 1

    exact_frac = float(np.mean(v_data["vq_valid"] >= 1.5))
    print(
        f"    [V ep 1/1] {n:,} rows ({100*exact_frac:.1f}% exact Max^n4) in {time.perf_counter()-t0:.1f}s "
        f"(lr={lr:.2e}, ce={tot_ce/max(1,steps):.3f}, mse={tot_mse/max(1,steps):.4f})",
        flush=True,
    )
    return {
        "v_ce": tot_ce / max(1, steps),
        "v_mse": tot_mse / max(1, steps),
        "exact_frac": exact_frac,
    }


def train_p_epoch(
    p_net: UTT6TransformerP,
    p_train_mod: nn.Module,
    p_ema: ModelEMA,
    opt_p: torch.optim.Optimizer,
    p_data: dict[str, np.ndarray],
    pass_data: dict[str, np.ndarray],
    bid_data: dict[str, np.ndarray],
    dev: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    batch_size: int,
    epochs: int,
    lr: float,
    label_smooth: float,
    bid_every: int,
    rng: np.random.Generator,
    warmup_cosine: bool = False,
) -> dict[str, float]:
    p_net.train()
    for pg in opt_p.param_groups:
        pg["lr"] = lr

    n = len(p_data["ppi"])
    n_pass = len(pass_data["tgt"]) if pass_data else 0
    n_bid = len(bid_data["tgt"]) if bid_data else 0
    if n < 16:
        return {"p_loss": 0.0, "p_top1": 0.0, "bel_acc": 0.0, "pass_ce": 0.0, "bid_ce": 0.0}

    total_steps_est = max(1, epochs * max(1, (n + batch_size - 1) // batch_size))
    warmup_st = max(5, min(60, total_steps_est // 15))

    tot_pl = 0.0
    tot_hits = 0
    tot_cnt = 0
    tot_bel_hits = 0
    tot_bel_cnt = 0
    tot_pass_ce = 0.0
    pass_steps = 0
    tot_bid_ce = 0.0
    bid_steps = 0
    steps = 0

    for ep in range(epochs):
        t_ep = time.perf_counter()
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 16:
                continue
            if warmup_cosine:
                st1 = steps + 1
                if st1 <= warmup_st:
                    lr_step = lr * (st1 / warmup_st)
                else:
                    pr = min(1.0, (st1 - warmup_st) / max(1, total_steps_est - warmup_st))
                    lr_step = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * pr)))
                for pg in opt_p.param_groups:
                    pg["lr"] = lr_step
            xc = torch.from_numpy(p_data["pc"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xs = torch.from_numpy(p_data["ps"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xg = torch.from_numpy(p_data["pg"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            xcl = torch.from_numpy(p_data["pcl"][idx]).to(dev, dtype=torch.float32, non_blocking=True)
            pm = torch.from_numpy(p_data["pm"][idx] > 0).to(dev, non_blocking=True)
            ppi = torch.from_numpy(p_data["ppi"][idx]).to(dev, non_blocking=True)
            pbel = torch.from_numpy(p_data["pbel"][idx]).to(dev, dtype=torch.long, non_blocking=True)

            # Label smoothing strictly over legal actions
            if label_smooth > 0.0:
                lcnt = pm.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                uni = pm.float() / lcnt
                ppi_s = (1.0 - label_smooth) * ppi + label_smooth * uni
            else:
                ppi_s = ppi

            opt_p.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                    act_l, _, _, bel_l = p_train_mod(xc, xs, xg, xcl)
            else:
                act_l, _, _, bel_l = p_train_mod(xc, xs, xg, xcl)

            act_l = act_l.float().masked_fill(~pm, -1e9)
            log_p = F.log_softmax(act_l, dim=-1)
            loss_p = -(ppi_s * torch.where(pm, log_p, torch.zeros_like(log_p))).sum(dim=-1).mean()

            bel_l = bel_l.float()
            valid_b = pbel < 4
            if valid_b.any():
                loss_bel = F.cross_entropy(bel_l[valid_b], pbel[valid_b])
            else:
                loss_bel = act_l.new_zeros(())

            loss_main = loss_p + 0.35 * loss_bel
            if scaler is not None:
                scaler.scale(loss_main).backward()
            else:
                loss_main.backward()

            # Interleaved PassHead batch (separate backward -> 3x lower peak VRAM, identical gradients!)
            if n_pass >= 16 and (steps % 2 == 0):
                ps_idx = rng.integers(0, n_pass, size=min(256, n_pass))
                pxc = torch.from_numpy(pass_data["pc"][ps_idx]).to(dev, dtype=torch.float32, non_blocking=True)
                pxs = torch.from_numpy(pass_data["ps"][ps_idx]).to(dev, dtype=torch.float32, non_blocking=True)
                pxg = torch.from_numpy(pass_data["pg"][ps_idx]).to(dev, dtype=torch.float32, non_blocking=True)
                pxcl = torch.from_numpy(pass_data["pcl"][ps_idx]).to(dev, dtype=torch.float32, non_blocking=True)
                phm = torch.from_numpy(pass_data["hm"][ps_idx] > 0).to(dev, non_blocking=True)
                ptgt = torch.from_numpy(pass_data["tgt"][ps_idx]).to(dev, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                        _, pl_out, _, _ = p_train_mod(pxc, pxs, pxg, pxcl)
                else:
                    _, pl_out, _, _ = p_train_mod(pxc, pxs, pxg, pxcl)
                pl_out = pl_out.float().masked_fill(~phm, -1e9)
                lp_pass = F.log_softmax(pl_out, dim=-1)
                loss_pass = -(ptgt * torch.where(phm, lp_pass, torch.zeros_like(lp_pass))).sum(dim=-1).mean()
                lp_scaled = 0.30 * loss_pass
                if scaler is not None:
                    scaler.scale(lp_scaled).backward()
                else:
                    lp_scaled.backward()
                tot_pass_ce += float(loss_pass.item())
                pass_steps += 1

            # Interleaved BidHead batch (separate backward -> frees graph immediately!)
            if n_bid >= 16 and (steps % max(1, bid_every) == 0):
                b_idx = rng.integers(0, n_bid, size=min(256, n_bid))
                bxc = torch.from_numpy(bid_data["pc"][b_idx]).to(dev, dtype=torch.float32, non_blocking=True)
                bxs = torch.from_numpy(bid_data["ps"][b_idx]).to(dev, dtype=torch.float32, non_blocking=True)
                bxg = torch.from_numpy(bid_data["pg"][b_idx]).to(dev, dtype=torch.float32, non_blocking=True)
                bxcl = torch.from_numpy(bid_data["pcl"][b_idx]).to(dev, dtype=torch.float32, non_blocking=True)
                bm = torch.from_numpy(bid_data["mask"][b_idx] > 0).to(dev, non_blocking=True)
                btgt = torch.from_numpy(bid_data["tgt"][b_idx]).to(dev, dtype=torch.long, non_blocking=True)
                if use_amp:
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                        _, _, bl_out, _ = p_train_mod(bxc, bxs, bxg, bxcl)
                else:
                    _, _, bl_out, _ = p_train_mod(bxc, bxs, bxg, bxcl)
                bl_out = bl_out.float().masked_fill(~bm, -1e9)
                loss_bid = F.cross_entropy(bl_out, btgt)
                lb_scaled = 0.30 * loss_bid
                if scaler is not None:
                    scaler.scale(lb_scaled).backward()
                else:
                    lb_scaled.backward()
                tot_bid_ce += float(loss_bid.item())
                bid_steps += 1

            if scaler is not None:
                scaler.unscale_(opt_p)
                nn.utils.clip_grad_norm_(p_net.parameters(), 1.0)
                scaler.step(opt_p)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(p_net.parameters(), 1.0)
                opt_p.step()

            p_ema.update(p_net)
            with torch.no_grad():
                tot_pl += float(loss_p.item())
                tot_hits += int((act_l.argmax(dim=-1) == ppi.argmax(dim=-1)).sum().item())
                tot_cnt += len(idx)
                if valid_b.any():
                    tot_bel_hits += int((bel_l[valid_b].argmax(dim=-1) == pbel[valid_b]).sum().item())
                    tot_bel_cnt += int(valid_b.sum().item())
            steps += 1

        print(
            f"    [P ep {ep+1}/{epochs}] {n:,} rows in {time.perf_counter()-t_ep:.1f}s "
            f"(lr={lr:.2e}, top1={100*tot_hits/max(1,tot_cnt):.1f}%, bel={100*tot_bel_hits/max(1,tot_bel_cnt):.1f}%)",
            flush=True,
        )

    return {
        "p_loss": tot_pl / max(1, steps),
        "p_top1": 100.0 * tot_hits / max(1, tot_cnt),
        "bel_acc": 100.0 * tot_bel_hits / max(1, tot_bel_cnt),
        "pass_ce": tot_pass_ce / max(1, pass_steps),
        "bid_ce": tot_bid_ce / max(1, bid_steps),
    }


@torch.inference_mode()
def eval_probe_v6(
    v_net: TransformerVContender,
    p_net: UTT6TransformerP,
    probe: dict[str, np.ndarray],
    dev: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    v_net.eval()
    p_net.eval()
    v_preds = []
    for s in range(0, len(probe["vc"]), 1024):
        e = min(len(probe["vc"]), s + 1024)
        xc = torch.from_numpy(probe["vc"][s:e]).to(dev)
        xs = torch.from_numpy(probe["vs"][s:e]).to(dev)
        xg = torch.from_numpy(probe["vg"][s:e]).to(dev)
        xcl = torch.from_numpy(probe["vcl"][s:e]).to(dev)
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                vp = v_net.forward_value_only(xc, xs, xg, xcl)
        else:
            vp = v_net.forward_value_only(xc, xs, xg, xcl)
        v_preds.append(vp.float().clamp(-1.0, 1.0).cpu().numpy())
    vp = np.concatenate(v_preds, axis=0)
    vy = probe["vy"]
    vm = probe["vmask"] > 0.5
    v_corr = float(np.corrcoef(vp[vm], vy[vm])[0, 1]) if np.std(vp[vm]) > 1e-8 else 0.0

    hits = tot = bel_hits = bel_tot = 0
    for s in range(0, len(probe["pc"]), 1024):
        e = min(len(probe["pc"]), s + 1024)
        xc = torch.from_numpy(probe["pc"][s:e]).to(dev)
        xs = torch.from_numpy(probe["ps"][s:e]).to(dev)
        xg = torch.from_numpy(probe["pg"][s:e]).to(dev)
        xcl = torch.from_numpy(probe["pcl"][s:e]).to(dev)
        pm = torch.from_numpy(probe["pm"][s:e] > 0).to(dev)
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                act_l, bel_l = p_net.forward_play(xc, xs, xg, xcl, need_belief=True)
        else:
            act_l, bel_l = p_net.forward_play(xc, xs, xg, xcl, need_belief=True)
        act_l = act_l.float().masked_fill(~pm, -1e9)
        hits += int(np.sum(act_l.argmax(dim=-1).cpu().numpy() == probe["pa"][s:e]))
        tot += e - s
        if "pbel" in probe and bel_l is not None:
            pb = probe["pbel"][s:e]
            vb = pb < 4
            if vb.any():
                bel_hits += int(np.sum(bel_l.float().argmax(dim=-1).cpu().numpy()[vb] == pb[vb]))
                bel_tot += int(vb.sum())
    return {
        "v_corr": round(v_corr, 4),
        "p_top1": round(100.0 * hits / max(1, tot), 2),
        "bel_acc": round(100.0 * bel_hits / max(1, bel_tot), 2),
    }


def run_speed_check(
    v_net: TransformerVContender,
    p_net: UTT6TransformerP,
    dev: torch.device,
    batch_size: int,
    compile_cuda: bool = False,
    *,
    smart_pass_bid: bool = True,
    pass_cands: int = 16,
    pass_worlds: int = 4,
    bid_worlds: int = 4,
    bid_max_cands: int = 6,
    rule_sampler: str = "v6",
) -> None:
    print(
        f"\n=== UTT v6.1 LIVE GPU SPEED CHECK (device={dev}, B={batch_size}, compile={compile_cuda}, "
        f"smart={smart_pass_bid}, rules={rule_sampler}) ===",
        flush=True,
    )
    ev, ep, epass, ebid = make_gpu_eval_fns_v6(
        v_net, p_net, dev, use_amp=(dev.type in ("cuda", "mps")), return_belief=True, compile_cuda=compile_cuda
    )
    sample_fn = sample_training_rules_v6 if rule_sampler == "v6" else sample_training_rules_v4
    rng = np.random.default_rng(42)
    for label, n_h, fi, fa, fp, target_h in [
        ("Phase A (N=256/48 + Max^n4, 6k/rd)", min(256, batch_size), 256, 48, 0.25, 6000),
        ("Phase B (N=400/64 + Max^n4, 6k/rd)", min(256, batch_size), 400, 64, 0.25, 6000),
    ]:
        rules = [sample_fn(rng) for _ in range(n_h)]
        pool = VecUTT6SelfPlayPool(
            batch_size=min(batch_size, n_h), full_iters=fi, fast_iters=fa, full_prob=fp,
            pass_cands=pass_cands, endgame_tricks_left=4, eg_worlds=4, eg_budget=30_000,
            use_belief=True, smart_pass_bid=smart_pass_bid,
            pass_worlds=pass_worlds, bid_worlds=bid_worlds, bid_max_cands=bid_max_cands,
            seed=99,
        )
        res = pool.generate_round(rules, ev, ep, eval_pass_fn=epass, eval_bid_fn=ebid)
        pool.close()
        hps = n_h / max(float(res["sec"]), 1e-6)
        evps = int(res["total_evals"]) / max(float(res["sec"]), 1e-6) / 1000.0
        est_gen_min = (target_h / max(hps, 1e-6)) / 60.0
        n_ex = int(np.sum(res["vq_valid"] >= 1.5))
        print(
            f"  {label}: {n_h}h in {res['sec']:.1f}s ({hps:.2f} h/s, {evps:.1f}k ev/s, "
            f"exact_Maxn4={n_ex}/{len(res['vy'])}, Pass={len(res['pass_tgt'])}, Bid={len(res['bid_tgt'])}) "
            f"-> est gen {est_gen_min:.1f}m + ~2m train = ~{est_gen_min+2:.1f} min/rd",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train UTT v6 14M Self-Play Universal Trick-Taking Engine")
    ap.add_argument("--rounds", type=int, default=30, help="Target final round (R01..rounds)")
    ap.add_argument("--phase-b-round", type=int, default=11, help="Round to ramp from N=256 to N=400")
    ap.add_argument("--r0-p-hands", type=int, default=32_000, help="Round-0 fast P bootstrap hands from P1_R09")
    ap.add_argument("--r0-batch-hands", type=int, default=512)
    ap.add_argument("--hands-phase-a", type=int, default=6000, help="Self-play hands/round in Phase A")
    ap.add_argument("--hands-phase-b", type=int, default=6000, help="Self-play hands/round in Phase B")
    ap.add_argument("--sp-batch", type=int, default=1024, help="Continuous-refill self-play pool size")
    ap.add_argument("--sp-chunk", type=int, default=2000, help="Hands per C pool chunk")
    ap.add_argument("--full-iters-a", type=int, default=256)
    ap.add_argument("--fast-iters-a", type=int, default=48)
    ap.add_argument("--full-prob-a", type=float, default=0.25)
    ap.add_argument("--full-iters-b", type=int, default=400)
    ap.add_argument("--fast-iters-b", type=int, default=64)
    ap.add_argument("--full-prob-b", type=float, default=0.25)
    ap.add_argument("--alpha-q-a", type=float, default=0.25)
    ap.add_argument("--alpha-q-b", type=float, default=0.35)
    ap.add_argument("--pass-cands", type=int, default=16, help="Candidate passes per passing hand (16 smart x 4 worlds = 64 V evals)")
    ap.add_argument("--pass-worlds", type=int, default=4, help="Imperfect-info worlds per candidate pass in v6.1 smart mode")
    ap.add_argument("--bid-worlds", type=int, default=4, help="Imperfect-info worlds per candidate bid in v6.1 smart mode")
    ap.add_argument("--bid-max-cands", type=int, default=6, help="Max candidate bids evaluated per seat in v6.1 smart mode")
    ap.add_argument("--legacy-pass-bid", action="store_true", help="Fall back to legacy random-pass / 1-world god-mode bidding")
    ap.add_argument("--rule-sampler", type=str, default="v6", choices=["v6", "v4"], help="Training rule curriculum (v6=balanced H=13 Nil & moon, 0% holdout)")
    ap.add_argument("--endgame-tricks-left", type=int, default=4)
    ap.add_argument("--eg-worlds", type=int, default=4)
    ap.add_argument("--eg-budget", type=int, default=30_000)
    ap.add_argument("--window", type=int, default=3, help="Replay window in rounds (stored in float16)")

    # Optimization
    ap.add_argument("--batch-size-v", type=int, default=512)
    ap.add_argument("--batch-size-p", type=int, default=512)
    ap.add_argument("--lr-v", type=float, default=1.5e-4)
    ap.add_argument("--lr-p", type=float, default=2.5e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs-p", type=int, default=2)
    ap.add_argument("--label-smooth", type=float, default=0.03)
    ap.add_argument("--ema-decay", type=float, default=0.999)

    # Seed checkpoints & sync
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "models_utt_v6"))
    ap.add_argument("--v-seed-ckpt", type=str, default="models_utt_v6/seed/utt_v6_bakeoff_scaled_14m_tf.pt")
    ap.add_argument("--v-seed-gh-tag", type=str, default="utt-v6-bakeoff")
    ap.add_argument("--v-seed-gh-asset", type=str, default="utt_v6_bakeoff_scaled_14m_tf.pt")
    ap.add_argument("--p1-ckpt", type=str, default="models/utt_v4_p1_r09.pt")
    ap.add_argument("--p1-gh-tag", type=str, default="utt-v4-p1-r06")
    ap.add_argument("--p1-gh-asset", type=str, default="utt_v4_r09.pt")
    ap.add_argument("--eval-hands", type=int, default=64, help="Held-out hands/game for 6-game exact Max^n(5) tracker")

    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=202606)
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--stop-at-round", type=int, default=-1)
    ap.add_argument("--max-total-min", type=float, default=0.0)
    ap.add_argument("--speed-check", action="store_true")
    ap.add_argument("--gh-sync", action="store_true")
    ap.add_argument("--gh-repo", type=str, default="gzamoranoit/hearts-ai")
    ap.add_argument("--gh-tag", type=str, default="utt-v6-checkpoints")
    ap.add_argument("--smoke", action="store_true", help="Fast local end-to-end R0+R1 smoke test (~45-60s)")
    args = ap.parse_args()

    if args.smoke:
        args.out_dir = str(ROOT / "scratch/utt_v6_selfplay_smoke")
        args.rounds = 1
        args.r0_p_hands = 128
        args.r0_batch_hands = 64
        args.hands_phase_a = 32
        args.sp_batch = 16
        args.sp_chunk = 32
        args.full_iters_a = 40
        args.fast_iters_a = 12
        args.pass_cands = 8
        args.pass_worlds = 2
        args.bid_worlds = 2
        args.eval_hands = 12
        args.batch_size_v = 64
        args.batch_size_p = 64
        args.epochs_p = 1
        args.v_seed_ckpt = ""
        args.gh_sync = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "utt_v6_train_log.jsonl"
    latest_path = out_dir / "utt_v6_latest.pt"

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        use_amp = True
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
        gpu_name = torch.cuda.get_device_name(0)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        use_amp = False
        amp_dtype = torch.float32
        scaler = None
        gpu_name = "Apple Silicon MPS"
    else:
        if args.require_gpu:
            raise RuntimeError("No GPU detected (--require-gpu set).")
        dev = torch.device("cpu")
        use_amp = False
        amp_dtype = torch.float32
        scaler = None
        gpu_name = "CPU"

    v_net = TransformerVContender(DEFAULT_V6_V_CFG).to(dev)
    p_net = UTT6TransformerP(DEFAULT_V6_P_CFG).to(dev)

    smart_pb = not args.legacy_pass_bid
    sample_rules_fn = sample_training_rules_v6 if args.rule_sampler == "v6" else sample_training_rules_v4

    print(
        f"=== UTT v6.1 Self-Play on {gpu_name} ({dev}, amp={use_amp}/{amp_dtype}) ===\n"
        f"  V_v6: {count_parameters(v_net)/1e6:.2f}M params (384d x 8L, 51-bin HL-Gauss + Same-Past-Trick)\n"
        f"  P_v6: {count_parameters(p_net)/1e6:.2f}M params (320d x 8L, Act+Pass+Bid+Belief + Same-Past-Trick)\n"
        f"  Pool: VecUTT6SelfPlayPool (Max^n({args.endgame_tricks_left}), B={args.sp_batch}, "
        f"smart_pass_bid={smart_pb} [pw={args.pass_worlds}, pc={args.pass_cands}, bw={args.bid_worlds}, bc={args.bid_max_cands}], "
        f"rules={args.rule_sampler}, window={args.window})",
        flush=True,
    )

    if args.speed_check:
        run_speed_check(
            v_net, p_net, dev, args.sp_batch, compile_cuda=args.compile,
            smart_pass_bid=smart_pb, pass_cands=args.pass_cands, pass_worlds=args.pass_worlds,
            bid_worlds=args.bid_worlds, bid_max_cands=args.bid_max_cands,
            rule_sampler=args.rule_sampler,
        )
        return

    gh_sync = GitHubReleaseSync(args.gh_repo, args.gh_tag) if args.gh_sync else None
    if gh_sync and gh_sync.enabled:
        print(f"  [GH-Sync] Active -> {args.gh_repo} [Draft Release: {args.gh_tag}]", flush=True)
        gh_sync.download_if_present(["utt_v6_latest.pt", "utt_v6_train_log.jsonl"], out_dir)

    v_ema = ModelEMA(v_net, decay=args.ema_decay)
    p_ema = ModelEMA(p_net, decay=args.ema_decay)
    opt_v = torch.optim.AdamW(v_net.parameters(), lr=args.lr_v, betas=(0.9, 0.95), weight_decay=args.wd)
    opt_p = torch.optim.AdamW(p_net.parameters(), lr=args.lr_p, betas=(0.9, 0.95), weight_decay=args.wd)

    start_round = 0
    if latest_path.exists() and not args.smoke:
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        v_net.load_state_dict(ck["v_state_dict"])
        p_net.load_state_dict(ck["p_state_dict"])
        v_ema.ema.load_state_dict(ck.get("v_ema_state_dict", ck["v_state_dict"]))
        p_ema.ema.load_state_dict(ck.get("p_ema_state_dict", ck["p_state_dict"]))
        v_ema.ema.to(dev).eval()
        p_ema.ema.to(dev).eval()
        v_ema.num_updates = int(ck.get("v_ema_updates", 500))
        p_ema.num_updates = int(ck.get("p_ema_updates", 500))
        if "opt_v" in ck:
            opt_v.load_state_dict(ck["opt_v"])
        if "opt_p" in ck:
            opt_p.load_state_dict(ck["opt_p"])
        start_round = int(ck.get("round", 0)) + 1
        print(f"  [Resume] Loaded {latest_path.name} -> resuming at R{start_round:02d}", flush=True)
    else:
        # Fresh start: load bake-off winner V (14.12M, 0.690!) if provided or downloadable from GitHub!
        if args.v_seed_ckpt:
            v_seed_p = Path(args.v_seed_ckpt)
            if not v_seed_p.exists() and args.v_seed_gh_tag and os.environ.get("GH_TOKEN"):
                GitHubReleaseSync(args.gh_repo, args.v_seed_gh_tag).download_if_present(
                    [args.v_seed_gh_asset], v_seed_p.parent
                )
                dl = v_seed_p.parent / args.v_seed_gh_asset
                if dl.exists() and dl != v_seed_p:
                    dl.rename(v_seed_p)
            if not v_seed_p.exists():
                raise FileNotFoundError(
                    f"Requested --v-seed-ckpt '{v_seed_p}' not found (and could not download from '{args.v_seed_gh_tag}'). "
                    "Refusing to silently fall back to random V init!"
                )
            vck = torch.load(v_seed_p, map_location="cpu", weights_only=False)
            vsd = vck["v_state_dict"] if "v_state_dict" in vck else vck
            v_net.load_state_dict(vsd)
            v_ema.ema.load_state_dict(vsd)
            v_ema.ema.to(dev).eval()
            v_ema.num_updates = 1000
            print(f"  [V-Seed] Loaded 14.12M bake-off winner V from {v_seed_p.name}!", flush=True)

    # Ensure P1_R09 is present for R0 P-bootstrap + held-out 6-game eval suite construction
    p1_path = Path(args.p1_ckpt)
    if not p1_path.exists() and args.p1_gh_tag and os.environ.get("GH_TOKEN"):
        GitHubReleaseSync(args.gh_repo, args.p1_gh_tag).download_if_present([args.p1_gh_asset], p1_path.parent)
        dl = p1_path.parent / args.p1_gh_asset
        if dl.exists() and dl != p1_path:
            dl.rename(p1_path)

    probe_specs = [
        ("hearts", ROOT / "utt_v4/probe_hearts_v4.npz", HEARTS_V4, True, False),
        ("sp2v2", ROOT / "utt_v4/probe_spades2v2_v4.npz", SPADES_2V2_V4, False, False),
        ("ohhell", ROOT / "utt_v4/probe_ohhell_v4.npz", OH_HELL_H7_V4, False, True),
        ("combo", ROOT / "utt_v4/probe_combo_playonly_v4.npz", CUSTOM_COMBO_PARITY_V4, True, False),
    ]
    probes = {k: replay_probe_v4(pth, r, has_pass=hp, is_ohhell=io) for k, pth, r, hp, io in probe_specs if pth.exists()}
    if probes:
        print("  Loaded read-only probes: " + ", ".join(probes.keys()), flush=True)

    # Build read-only 6-game exact Max^n(5) eval suite ONCE (~6s) & print P1_R09 reference bar!
    eval_suite = None
    if p1_path.exists() and args.eval_hands > 0:
        v_p1_tmp, p_p1_tmp, _ = load_utt4_ckpt(p1_path, device=dev, use_ema=True)
        v_p1_tmp.eval()
        p_p1_tmp.eval()
        eval_suite = build_eval_suite(
            p_p1_tmp, dev, use_amp, amp_dtype,
            hands_per_game=args.eval_hands,
            n_threads=min(16, max(2, os.cpu_count() or 4)),
            seed=990001,
        )
        p1_ref_ev = evaluate_v_model(v_p1_tmp, eval_suite, dev, use_amp, amp_dtype)
        pg_ref = p1_ref_ev["per_game"]
        print(
            f"  [P1_R09 REF] comp_R={p1_ref_ev['composite_R']:.4f} "
            f"(end={p1_ref_ev['mean_end_R']:.4f}, mid={p1_ref_ev['mean_mid_R']:.4f}, ZS={p1_ref_ev['zeroshot_R']:.4f}) | "
            f"H={pg_ref['Hearts']['end_R']:.3f} SpN={pg_ref['Spades_BidNil']['end_R']:.3f} OhH={pg_ref['OhHell_H7']['end_R']:.3f}",
            flush=True,
        )
        if probes:
            p1_pr = {k: eval_probe_v6(v_p1_tmp, p_p1_tmp, pr, dev, use_amp=use_amp, amp_dtype=amp_dtype) for k, pr in probes.items()}
            print(
                "  [P1_R09 PROBES] " + " | ".join(
                    f"{k}:V={m['v_corr']:.3f}/P={m['p_top1']:.1f}%/B={m['bel_acc']:.1f}%" for k, m in p1_pr.items()
                ),
                flush=True,
            )
        del v_p1_tmp, p_p1_tmp
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    v_train_mod: nn.Module = torch.compile(v_net, dynamic=True) if (args.compile and dev.type == "cuda") else v_net
    p_train_mod: nn.Module = torch.compile(p_net, dynamic=True) if (args.compile and dev.type == "cuda") else p_net
    ev_ema_infer, ep_ema_infer, epass_ema_infer, ebid_ema_infer = make_gpu_eval_fns_v6(
        v_ema.ema, p_ema.ema, dev, use_amp=use_amp, return_belief=True, compile_cuda=args.compile
    )

    v_buf: deque = deque(maxlen=args.window)
    p_buf: deque = deque(maxlen=args.window)
    pass_buf: deque = deque(maxlen=args.window)
    bid_buf: deque = deque(maxlen=args.window)

    end_round = args.rounds if args.stop_at_round < 0 else min(args.rounds, args.stop_at_round)
    t_session = time.perf_counter()

    for rd in range(start_round, end_round + 1):
        t_rd = time.perf_counter()
        rng_rd = np.random.default_rng(args.seed + rd * 100003)

        if rd == 0:
            assert p1_path.exists(), f"Need P1_R09 checkpoint at {p1_path} for Round-0 P bootstrap!"
            print(f"\n================ [UTT v6 R00] Smart Bootstrap (14M V seed + {args.r0_p_hands:,}h P bootstrap) ================", flush=True)
            p_stats = run_r0_p_bootstrap(
                p_net, p_train_mod, p_ema, opt_p, p1_path,
                n_hands=args.r0_p_hands, batch_hands=args.r0_batch_hands, bs=args.batch_size_p,
                dev=dev, use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler, seed=args.seed,
            )
            v_stats = {"v_ce": 0.0, "v_mse": 0.0, "exact_frac": 0.0}
            gen_s = p_stats.get("r0_sec", 0.0)
            hands_this = args.r0_p_hands
            phase_tag = "R0-Boot"
        else:
            in_b = rd >= args.phase_b_round
            phase_tag = "PhaseB" if in_b else "PhaseA"
            hands_this = args.hands_phase_b if in_b else args.hands_phase_a
            fi = args.full_iters_b if in_b else args.full_iters_a
            fa = args.fast_iters_b if in_b else args.fast_iters_a
            fp = args.full_prob_b if in_b else args.full_prob_a
            alpha_q = args.alpha_q_b if in_b else args.alpha_q_a

            print(
                f"\n================ [UTT v6 R{rd:02d}/{args.rounds}] {phase_tag}: {hands_this:,}h "
                f"(N={fi}/{fa}, fp={fp}, Max^n({args.endgame_tricks_left}), aq={alpha_q}) ================",
                flush=True,
            )

            # Generate self-play round in RAM-safe chunks
            t_gen = time.perf_counter()
            v_chunks, p_chunks, pass_chunks, bid_chunks = [], [], [], []
            rem = hands_this
            ci = 0
            while rem > 0:
                nh = min(args.sp_chunk, rem)
                rules = [sample_rules_fn(rng_rd) for _ in range(nh)]
                pool = VecUTT6SelfPlayPool(
                    batch_size=min(args.sp_batch, nh),
                    full_iters=fi, fast_iters=fa, full_prob=fp,
                    c_puct=1.25, fpu_reduction=0.08, dirichlet_eps=0.20,
                    pass_cands=args.pass_cands,
                    endgame_tricks_left=args.endgame_tricks_left,
                    eg_worlds=args.eg_worlds, eg_budget=args.eg_budget,
                    use_belief=True,
                    smart_pass_bid=smart_pb,
                    pass_worlds=args.pass_worlds,
                    bid_worlds=args.bid_worlds,
                    bid_max_cands=args.bid_max_cands,
                    seed=int(rng_rd.integers(1, 2**31 - 1)),
                )
                try:
                    res = pool.generate_round(
                        rules, ev_ema_infer, ep_ema_infer,
                        eval_pass_fn=epass_ema_infer,
                        eval_bid_fn=ebid_ema_infer,
                        progress_every=max(500, nh // 2) if nh >= 500 else 0,
                        tag=f"R{rd:02d}-c{ci}",
                    )
                finally:
                    pool.close()
                v_chunks.append(_pack_v_chunk(res))
                p_chunks.append(_pack_p_chunk(res))
                pass_chunks.append(_pack_pass_chunk(res))
                bid_chunks.append(_pack_bid_chunk(res))
                rem -= nh
                ci += 1

            gen_s = time.perf_counter() - t_gen
            v_rd = _concat_dicts(v_chunks)
            p_rd = _concat_dicts(p_chunks)
            pass_rd = _concat_dicts(pass_chunks)
            bid_rd = _concat_dicts(bid_chunks)
            v_buf.append(v_rd)
            p_buf.append(p_rd)
            pass_buf.append(pass_rd)
            bid_buf.append(bid_rd)

            print(
                f"  [GEN] {hands_this:,}h in {gen_s:.1f}s ({hands_this/max(gen_s,1e-6):.1f} h/s) | "
                f"V={len(v_rd['vy']):,} (exact={int((v_rd['vq_valid']>=1.5).sum()):,}), "
                f"P={len(p_rd['ppi']):,}, Pass={len(pass_rd['tgt']):,}, Bid={len(bid_rd['tgt']):,}",
                flush=True,
            )

            # Cosine LR across rounds 1..rounds
            prog = (rd - 1) / max(1, args.rounds - 1)
            cos_mult = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
            lr_v_now = args.lr_v * cos_mult
            lr_p_now = args.lr_p * cos_mult

            v_train_data = _concat_dicts(list(v_buf))
            p_train_data = _concat_dicts(list(p_buf))
            pass_train_data = _concat_dicts(list(pass_buf))
            bid_train_data = _concat_dicts(list(bid_buf))

            v_stats = train_v_epoch(
                v_net, v_train_mod, v_ema, opt_v, v_train_data, dev,
                use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
                batch_size=args.batch_size_v, lr=lr_v_now, alpha_q=alpha_q, rng=rng_rd,
            )
            p_stats = train_p_epoch(
                p_net, p_train_mod, p_ema, opt_p,
                p_train_data, pass_train_data, bid_train_data, dev,
                use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
                batch_size=args.batch_size_p, epochs=args.epochs_p, lr=lr_p_now,
                label_smooth=args.label_smooth, bid_every=3, rng=rng_rd,
            )

        # ---- Read-Only Evaluation (6-Game Exact Max^n(5) Suite + 4 UTT v4 Probes) ----
        ev_suite_res = (
            evaluate_v_model(v_ema.ema, eval_suite, dev, use_amp, amp_dtype)
            if eval_suite is not None
            else None
        )
        probe_res = {
            k: eval_probe_v6(v_ema.ema, p_ema.ema, pr, dev, use_amp=use_amp, amp_dtype=amp_dtype)
            for k, pr in probes.items()
        }

        rd_s = time.perf_counter() - t_rd
        if ev_suite_res is not None:
            pg = ev_suite_res["per_game"]
            print(
                f"  [EVAL R{rd:02d}] comp_R={ev_suite_res['composite_R']:.4f} "
                f"(end={ev_suite_res['mean_end_R']:.4f}, mid={ev_suite_res['mean_mid_R']:.4f}, ZS={ev_suite_res['zeroshot_R']:.4f}) | "
                f"H={pg['Hearts']['end_R']:.3f} SpN={pg['Spades_BidNil']['end_R']:.3f} OhH={pg['OhHell_H7']['end_R']:.3f} | "
                f"rd={rd_s:.1f}s",
                flush=True,
            )
        if probe_res:
            p_str = " | ".join(
                f"{k}:V={m['v_corr']:.3f}/P={m['p_top1']:.1f}%/B={m['bel_acc']:.1f}%"
                for k, m in probe_res.items()
            )
            print(f"  [PROBES] {p_str}", flush=True)

        # ---- Save Checkpoints + Sync to GitHub Draft Release ----
        extra = {
            "round": rd,
            "phase": phase_tag,
            "opt_v": opt_v.state_dict(),
            "opt_p": opt_p.state_dict(),
            "v_stats": v_stats,
            "p_stats": p_stats,
            "eval_suite": ev_suite_res,
            "probes": probe_res,
        }
        save_utt6_ckpt(latest_path, v_net, p_net, v_ema, p_ema, extra=extra)
        rd_ckpt = out_dir / f"utt_v6_r{rd:02d}.pt"
        save_utt6_ckpt(rd_ckpt, v_net, p_net, v_ema, p_ema, extra={"round": rd, "phase": phase_tag, "eval_suite": ev_suite_res, "probes": probe_res})

        log_row = {
            "round": rd,
            "phase": phase_tag,
            "hands": hands_this,
            "gen_sec": round(gen_s, 1),
            "round_sec": round(rd_s, 1),
            "v_stats": v_stats,
            "p_stats": p_stats,
            "eval_suite": ev_suite_res,
            "probes": probe_res,
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(log_row) + "\n")

        if gh_sync and gh_sync.enabled:
            to_up = [latest_path, log_path]
            if rd == 0 or (rd % 2 == 0) or rd == end_round:
                to_up.append(rd_ckpt)
            n_up = gh_sync.upload_files(to_up)
            print(f"  [GH-Sync] Uploaded {n_up} files (R{rd:02d} -> {args.gh_tag})", flush=True)

        if args.max_total_min > 0 and (time.perf_counter() - t_session) / 60.0 >= args.max_total_min:
            print(f"\n[STOP] Reached --max-total-min={args.max_total_min:.0f}m cleanly after R{rd:02d}.", flush=True)
            break

    print("\n=== UTT v6 Self-Play Session Complete ===", flush=True)


if __name__ == "__main__":
    main()
