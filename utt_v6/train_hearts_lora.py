"""UTT v6.1 Hearts Specialist LoRA Trainer (R16 Base + Modular ~10 MB Hearts LoRA Cartridge).

Tests the core scientific hypothesis cleanly with ZERO L6-v3 leakage:
  Can our 24M universal Transformer (R16, which had 0.0% Hearts in training) beat L6-v3 on Hearts
  once specialized purely through its own Hearts self-play + exact Max^n(5)/Max^n(4) ground truth?

Architecture & Safety:
  - Loads models_utt_v6/utt_v6_r16.pt strictly READ-ONLY (never touches base weights or utt-v6-checkpoints!).
  - Injects LoRA (default rank=32, alpha=64) into all 8 Transformer blocks of V & P + unfreezes task heads
    and tiny rel_bias parameters (~2.5M trainable params = ~10% of 24M; set --lora-rank 0 for full fine-tune).
  - Merges EMA weights into plain un-wrapped inference models before each round -> 100% native R16 speed
    under torch.compile during self-play (zero LoRA inference overhead!).
  - Syncs tiny ~10-14 MB cartridges (`utt_v6_r16_hearts_lora_latest.pt`, `..._rXX.pt`) to separate
    GitHub Draft Release `utt-v6-hearts-lora`.

2-Stage Training (~1.5h fast gate on Colab L4, auto-resumable for R05..R08+):
  - Stage 1 (R00, ~6-10 min): 20,000 pure Hearts rollouts from R16 + exact 5-trick Max^n(5) V & Q->P targets.
  - Stage 2 (R01..R04, ~18 min/rd): 3,000 pure Hearts self-play hands/rd (N=256/48 + Max^n(4) V & Q->P +
    Smart 4-world Passing with explicit moon-keep candidate!).
  - Live after every round (~6s): Held-out exact Max^n(5) Hearts eval + Hearts probe + live 100-deal (400-hand)
    N=0 H2H match against frozen base R16!
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utt_v4.build_probes import replay_probe_v4
from utt_v4.c_backend import (
    UTT4_CL_DIM,
    UTT4_MAX_CLAUSES,
    UTT4_PC_DIM,
    UTT4_PG_DIM,
    UTT4_PS_DIM,
    UTT4_VAUX_DIM,
    UTT4_VC_DIM,
    UTT4_VG_DIM,
    UTT4_VS_DIM,
    VecUTT4Env,
)
from utt_v4.gh_release_sync import GitHubReleaseSync
from utt_v4.rules import HEARTS_V4, TrickRulesV4
from utt_v4.transformer import ModelEMA, UTT4BackboneConfig
from utt_v5.train_utt_v5_ptie import sample_plackett_luce_np
from utt_v6.archs import TransformerVContender
from utt_v6.bakeoff_v6_l4 import _p_forward_pass, _p_forward_play, build_eval_suite, evaluate_v_model
from utt_v6.c_teacher import VecUTT6SelfPlayPool, solve_exact_batch_env, teacher_eval_q_batch
from utt_v6.lora import (
    inject_lora_v6,
    save_lora_cartridge,
    sync_lora_to_plain_model,
)
from utt_v6.train_utt_v6_selfplay import (
    _concat_dicts,
    _pack_bid_chunk,
    _pack_p_chunk,
    _pack_pass_chunk,
    _pack_v_chunk,
    eval_probe_v6,
    train_p_epoch,
    train_v_epoch,
)
from utt_v6.v6_pair import (
    DEFAULT_V6_P_CFG,
    DEFAULT_V6_V_CFG,
    UTT6TransformerP,
    load_utt6_ckpt,
    make_gpu_eval_fns_v6,
)


@torch.inference_mode()
def _p_forward_play_and_belief(
    p_net: UTT6TransformerP,
    pc: np.ndarray,
    ps: np.ndarray,
    pg: np.ndarray,
    pcl: np.ndarray,
    dev: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    need_belief: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    tc = torch.from_numpy(pc).to(dev, non_blocking=True)
    ts = torch.from_numpy(ps).to(dev, non_blocking=True)
    tg = torch.from_numpy(pg).to(dev, non_blocking=True)
    tcl = torch.from_numpy(pcl).to(dev, non_blocking=True)
    if use_amp:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            al, bl = p_net.forward_play(tc, ts, tg, tcl, need_belief=need_belief)
    else:
        al, bl = p_net.forward_play(tc, ts, tg, tcl, need_belief=need_belief)
    al_np = al.float().cpu().numpy()
    bl_np = torch.softmax(bl.float(), dim=-1).cpu().numpy() if (need_belief and bl is not None) else None
    return al_np, bl_np


def sample_pure_hearts_rules(n: int, rng: np.random.Generator) -> list[TrickRulesV4]:
    """25% Left, 25% Right, 25% Across, 25% Keep — 100% Standard Hearts."""
    dirs = rng.integers(0, 4, size=n)
    cache = {d: HEARTS_V4.with_pass_dir(d).normalized() for d in range(4)}
    return [cache[int(d)] for d in dirs]


# ---------------------------------------------------------------------------
# Live N=0 Duplicate 1v3 Hearts H2H vs Frozen Base R16 (~4s on L4!)
# ---------------------------------------------------------------------------

def eval_n0_hearts_vs_base(
    p_cand: UTT6TransformerP,
    p_base: UTT6TransformerP,
    dev: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
    num_deals: int = 100,
    seed: int = 61905,
) -> dict[str, float]:
    """Fast 1v3 duplicate Hearts N=0 match (cand vs 3x frozen base R16). Negative pen_diff = LoRA beats R16!"""
    p_cand.eval()
    p_base.eval()
    rng = np.random.default_rng(seed)
    B = num_deals * 4
    deals = []
    rules = []
    cand_seat = np.zeros(B, dtype=np.int32)
    pass_dirs = [1, 2, 3, 0]
    for di in range(num_deals):
        perm = rng.permutation(52)
        hand4 = [sorted(int(c) for c in perm[s * 13 : (s + 1) * 13]) for s in range(4)]
        r = HEARTS_V4.with_pass_dir(pass_dirs[di % 4]).normalized()
        for cs in range(4):
            deals.append(hand4)
            rules.append(r)
            cand_seat[di * 4 + cs] = cs

    env = VecUTT4Env(B)
    env.reset_from_hands(rules, deals, starters=[0] * B)

    # 1. Passing phase ONLY on slots where phases == 1 (sub-env keeps Keep hands 100% untouched!)
    _, _, phases0, done0, _, _ = env.get_meta()
    pass_slots = np.flatnonzero((phases0 == 1) & (done0 == 0))
    if len(pass_slots) > 0:
        state_sz = env._sz
        ep = VecUTT4Env(len(pass_slots))
        for pos, i in enumerate(pass_slots):
            ep._buf[pos * state_sz : (pos + 1) * state_sz] = env._buf[int(i) * state_sz : (int(i) + 1) * state_sz]
        pass_q: dict[tuple[int, int], list[int]] = {}
        while True:
            _, players_e, phases_e, done_e, _, _ = ep.get_meta()
            p_pos = np.flatnonzero((phases_e == 1) & (done_e == 0))
            if len(p_pos) == 0:
                break
            need_c = [
                int(pos) for pos in p_pos
                if (int(pos), int(players_e[pos])) not in pass_q
                and int(players_e[pos]) == int(cand_seat[int(pass_slots[pos])])
            ]
            need_b = [
                int(pos) for pos in p_pos
                if (int(pos), int(players_e[pos])) not in pass_q
                and int(players_e[pos]) != int(cand_seat[int(pass_slots[pos])])
            ]
            if need_c or need_b:
                pc, ps, pg, pcl, pm, _ = ep.encode_p()
                for grp, model in ((need_c, p_cand), (need_b, p_base)):
                    if not grp:
                        continue
                    pl = _p_forward_pass(model, pc[grp], ps[grp], pg[grp], pcl[grp], dev, use_amp, amp_dtype)
                    for j, pos in enumerate(grp):
                        leg = np.flatnonzero(pm[pos] > 0)
                        top3 = leg[np.argsort(pl[j, leg])[-3:]].tolist()
                        pass_q[(pos, int(players_e[pos]))] = top3
            acts_e = np.zeros(len(pass_slots), dtype=np.int32)
            for pos in p_pos:
                acts_e[int(pos)] = pass_q[(int(pos), int(players_e[pos]))].pop(0)
            ep.step(acts_e)
        for pos, i in enumerate(pass_slots):
            env._buf[int(i) * state_sz : (int(i) + 1) * state_sz] = ep._buf[pos * state_sz : (pos + 1) * state_sz]

    # 2. Play phase (greedy argmax P)
    while True:
        masks, players, _, done, _, _ = env.get_meta()
        if done.all():
            break
        active = np.flatnonzero(done == 0)
        acts = np.zeros(B, dtype=np.int32)
        c_list, b_list = [], []
        for i in active:
            leg = np.flatnonzero(masks[i])
            if len(leg) == 1:
                acts[i] = int(leg[0])
            elif int(players[i]) == int(cand_seat[i]):
                c_list.append(int(i))
            else:
                b_list.append(int(i))
        if c_list or b_list:
            pc, ps, pg, pcl, _, _ = env.encode_p()
            for grp, model in ((c_list, p_cand), (b_list, p_base)):
                if not grp:
                    continue
                al = _p_forward_play(model, pc[grp], ps[grp], pg[grp], pcl[grp], dev, use_amp, amp_dtype)
                for j, idx in enumerate(grp):
                    leg = np.flatnonzero(masks[idx])
                    acts[idx] = int(leg[int(np.argmax(al[j, leg]))])
        env.step(acts)

    _, _, _, _, moons, rew = env.get_meta()
    # In HEARTS_V4, reward = -penalty / 26.0 -> penalty = -rew * 26.0
    pen = -rew.astype(np.float64) * 26.0
    # Hard mathematical invariant: every finished Hearts hand MUST sum to 26 (normal) or 78 (moon)!
    exp_sum = np.where(moons >= 0, 78.0, 26.0)
    if not np.allclose(pen.sum(axis=1), exp_sum, atol=1e-2):
        raise RuntimeError(f"Hearts penalty conservation violated! max_err={np.abs(pen.sum(axis=1) - exp_sum).max():.4f}")
    c_sc = np.zeros((num_deals, 4), dtype=np.float64)
    b_sc = np.zeros((num_deals, 4), dtype=np.float64)
    c_moons = b_moons = 0
    for di in range(num_deals):
        for cs in range(4):
            idx = di * 4 + cs
            c_sc[di, cs] = pen[idx, cs]
            b_sc[di, cs] = sum(pen[idx, q] for q in range(4) if q != cs) / 3.0
            ms = int(moons[idx])
            if ms >= 0:
                if ms == cs:
                    c_moons += 1
                else:
                    b_moons += 1
    diffs = (c_sc - b_sc).mean(axis=1)
    m = float(diffs.mean())
    se = float(diffs.std(ddof=1) / math.sqrt(max(1, num_deals)))
    p_val = float(math.erfc(abs(m) / max(se, 1e-12) / math.sqrt(2.0)))
    return {
        "cand_pen": round(float(c_sc.mean()), 3),
        "base_pen": round(float(b_sc.mean()), 3),
        "pen_diff": round(m, 3),
        "ci95": round(1.96 * se, 3),
        "p": round(p_val, 4),
        "cand_moons": int(c_moons),
        "base_moons_per_seat": round(b_moons / 3.0, 2),
    }


# ---------------------------------------------------------------------------
# Stage 1 (R00): Fast Pure-Hearts Exact Max^n(5) Warmup (~6-10 min on L4!)
# ---------------------------------------------------------------------------

def generate_hearts_s1_warmup(
    p_base: UTT6TransformerP,
    n_hands: int,
    batch_hands: int,
    dev: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
    n_threads: int,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Roll out pure Hearts hands from R16, solve exact Max^n(5) for V (last 5 tricks) & exact Q->P (t_left=5)!"""
    t0 = time.perf_counter()
    v_parts: list[dict[str, np.ndarray]] = []
    p_parts: list[dict[str, np.ndarray]] = []
    done_h = 0

    while done_h < n_hands:
        m = min(batch_hands, n_hands - done_h)
        rules = sample_pure_hearts_rules(m, rng)
        env = VecUTT4Env(m)
        env.reset_random(rules, seed=int(rng.integers(1, 2**31 - 1)))

        # 1. Passing phase ONLY on slots where phases == 1 (sub-env keeps Keep hands 100% untouched!)
        _, _, phases0, done0, _, _ = env.get_meta()
        pass_slots = np.flatnonzero((phases0 == 1) & (done0 == 0))
        if len(pass_slots) > 0:
            state_sz = env._sz
            ep = VecUTT4Env(len(pass_slots))
            for pos, i in enumerate(pass_slots):
                ep._buf[pos * state_sz : (pos + 1) * state_sz] = env._buf[int(i) * state_sz : (int(i) + 1) * state_sz]
            pass_q: dict[tuple[int, int], list[int]] = {}
            while True:
                _, players_e, phases_e, done_e, _, _ = ep.get_meta()
                p_pos = np.flatnonzero((phases_e == 1) & (done_e == 0))
                if len(p_pos) == 0:
                    break
                need = [int(pos) for pos in p_pos if (int(pos), int(players_e[pos])) not in pass_q]
                if need:
                    pc, ps, pg, pcl, pm, _ = ep.encode_p()
                    pl = _p_forward_pass(p_base, pc[need], ps[need], pg[need], pcl[need], dev, use_amp, amp_dtype)
                    for j, pos in enumerate(need):
                        chosen, _ = sample_plackett_luce_np(pl[j], pm[pos], 3, 0.30, rng)
                        pass_q[(pos, int(players_e[pos]))] = list(chosen)
                acts_e = np.zeros(len(pass_slots), dtype=np.int32)
                for pos in p_pos:
                    acts_e[int(pos)] = pass_q[(int(pos), int(players_e[pos]))].pop(0)
                ep.step(acts_e)
            for pos, i in enumerate(pass_slots):
                env._buf[int(i) * state_sz : (int(i) + 1) * state_sz] = ep._buf[pos * state_sz : (pos + 1) * state_sz]

        # 2. Play out all 13 tricks, snapshotting V at trick boundaries & solving exact Max^n(5)!
        # Store midgame V snapshots (filled with final hand reward z) & exact Max^n(5) V snapshots directly.
        mid_vc, mid_vs, mid_vg, mid_vcl, mid_hidx, mid_ref = [], [], [], [], [], []
        ex_vc, ex_vs, ex_vg, ex_vcl, ex_vy = [], [], [], [], []
        p_pc, p_ps, p_pg, p_pcl, p_pm, p_ppi, p_bel = [], [], [], [], [], [], []

        ply = 0
        inv_t = 1.0 / 0.25
        while True:
            masks, players, _, done, _, _ = env.get_meta()
            if done.all():
                break
            active = np.flatnonzero(done == 0)
            t_idx = ply // 4
            t_len = ply % 4
            t_left = 13 - t_idx

            # Snapshot V: exact Max^n(5) on tactical endgames (t_left=2..5, trick start + 20% mid-trick);
            # midgame rollout z on t_left>=6 (trick start + 25% mid-trick). Skip trivial t_left==1!
            if 2 <= t_left <= 5 and ((t_len == 0) or (rng.random() < 0.20)):
                vc, vs, vg, vcl = env.encode_v()
                am = (done == 0).astype(np.uint8)
                v4_ex, ok_ex = solve_exact_batch_env(env, am, per_state_budget=150_000, n_threads=n_threads)
                ok_i = np.flatnonzero(ok_ex > 0)
                if len(ok_i) > 0:
                    ex_vc.append(vc[ok_i].astype(np.float16))
                    ex_vs.append(vs[ok_i].astype(np.float16))
                    ex_vg.append(vg[ok_i].astype(np.float16))
                    ex_vcl.append(vcl[ok_i].astype(np.float16))
                    ex_vy.append(v4_ex[ok_i].astype(np.float32))
            elif t_left >= 6 and ((t_len == 0) or (rng.random() < 0.25)):
                vc, vs, vg, vcl = env.encode_v()
                mid_vc.append(vc[active].astype(np.float16))
                mid_vs.append(vs[active].astype(np.float16))
                mid_vg.append(vg[active].astype(np.float16))
                mid_vcl.append(vcl[active].astype(np.float16))
                mid_hidx.append(active.copy())
                mid_ref.append(players[active].copy())

            # Forward P once (also fetch belief_probs on t_left in {4,5} for belief-guided exact Q->P!)
            pc, ps, pg, pcl, pm, bel = env.encode_p()
            need_eg_p = t_left in (4, 5)
            al, bel_pr = _p_forward_play_and_belief(
                p_base, pc[active], ps[active], pg[active], pcl[active],
                dev, use_amp, amp_dtype, need_belief=need_eg_p,
            )
            if need_eg_p:
                lcnt = (masks[active] > 0).sum(axis=-1)
                pick_mask = (lcnt >= 2) & (rng.random(len(active)) < 0.08)
                pick_pos = np.flatnonzero(pick_mask)
                if len(pick_pos) > 0:
                    pick_i = active[pick_pos]
                    obs_l = [env.get_obs(int(i), int(players[i])) for i in pick_i]
                    bel_sel = bel_pr[pick_pos] if bel_pr is not None else None
                    q_mat, _, _, meta = teacher_eval_q_batch(
                        obs_l, belief_probs=bel_sel, num_worlds=8, per_world_budget=100_000,
                        n_threads=n_threads, seed=int(rng.integers(1, 2**62)),
                    )
                    ok_k = [k for k in range(len(pick_i)) if int(meta[k, 1]) >= 4]
                    if ok_k:
                        ki = pick_i[ok_k]
                        q_sel = q_mat[ok_k]
                        m_sel = masks[ki] > 0
                        q_sh = np.where(m_sel, q_sel.astype(np.float64) / 0.05, -1e9)
                        q_sh -= q_sh.max(axis=-1, keepdims=True)
                        pr_q = np.where(m_sel, np.exp(q_sh), 0.0)
                        pr_q /= np.maximum(pr_q.sum(axis=-1, keepdims=True), 1e-12)
                        p_pc.append(pc[ki].astype(np.float16))
                        p_ps.append(ps[ki].astype(np.float16))
                        p_pg.append(pg[ki].astype(np.float16))
                        p_pcl.append(pcl[ki].astype(np.float16))
                        p_pm.append(pm[ki].astype(np.uint8))
                        p_ppi.append(pr_q.astype(np.float32))
                        p_bel.append(bel[ki].astype(np.uint8))

            # Step with R16 P (Gumbel temp=0.25)
            act_m = masks[active] > 0
            u = rng.uniform(1e-7, 1.0 - 1e-7, size=al.shape)
            g = -np.log(-np.log(u))
            sc = np.where(act_m, al.astype(np.float64) * inv_t + g, -1e30)
            acts = np.zeros(m, dtype=np.int32)
            acts[active] = np.argmax(sc, axis=-1).astype(np.int32)
            env.step(acts)
            ply += 1

        # Fill midgame V targets with actual hand outcomes (rotated relative to ref seat)
        _, _, _, _, moons, rew = env.get_meta()
        pen_chk = (-rew.astype(np.float64) * 26.0).sum(axis=1)
        exp_chk = np.where(moons >= 0, 78.0, 26.0)
        if not np.allclose(pen_chk, exp_chk, atol=1e-2):
            raise RuntimeError(f"S1 Hearts penalty conservation violated! max_err={np.abs(pen_chk - exp_chk).max():.4f}")
        b_vc, b_vs, b_vg, b_vcl, b_vy, b_vq, b_vqv, b_va = [], [], [], [], [], [], [], []
        if mid_vc:
            mvc = np.concatenate(mid_vc, axis=0)
            mvs = np.concatenate(mid_vs, axis=0)
            mvg = np.concatenate(mid_vg, axis=0)
            mvcl = np.concatenate(mid_vcl, axis=0)
            mh = np.concatenate(mid_hidx, axis=0)
            mr = np.concatenate(mid_ref, axis=0)
            mvy = np.empty((len(mh), 4), dtype=np.float32)
            for off in range(4):
                mvy[:, off] = rew[mh, (mr + off) & 3]
            mva = np.zeros((len(mh), UTT4_VAUX_DIM), dtype=np.float32)
            mva[:, 4] = (moons[mh] >= 0).astype(np.float32)
            b_vc.append(mvc); b_vs.append(mvs); b_vg.append(mvg); b_vcl.append(mvcl)
            b_vy.append(mvy); b_vq.append(np.zeros_like(mvy)); b_vqv.append(np.zeros(len(mh), dtype=np.float32))
            b_va.append(mva)
        if ex_vc:
            evc = np.concatenate(ex_vc, axis=0)
            evs = np.concatenate(ex_vs, axis=0)
            evg = np.concatenate(ex_vg, axis=0)
            evcl = np.concatenate(ex_vcl, axis=0)
            evy = np.concatenate(ex_vy, axis=0)
            eva = np.zeros((len(evy), UTT4_VAUX_DIM), dtype=np.float32)
            eva[:, 4] = ((evy <= -0.99).sum(axis=-1) == 3).astype(np.float32)
            b_vc.append(evc); b_vs.append(evs); b_vg.append(evg); b_vcl.append(evcl)
            b_vy.append(evy); b_vq.append(evy); b_vqv.append(np.full(len(evy), 2.0, dtype=np.float32))
            b_va.append(eva)

        n_v = sum(len(x) for x in b_vy)
        v_parts.append({
            "vc": np.concatenate(b_vc, axis=0),
            "vs": np.concatenate(b_vs, axis=0),
            "vg": np.concatenate(b_vg, axis=0),
            "vcl": np.concatenate(b_vcl, axis=0),
            "vy": np.concatenate(b_vy, axis=0),
            "vmask": np.ones((n_v, 4), dtype=np.float32),
            "vaux": np.concatenate(b_va, axis=0),
            "vq": np.concatenate(b_vq, axis=0),
            "vq_valid": np.concatenate(b_vqv, axis=0),
        })
        if p_pc:
            p_parts.append({
                "pc": np.concatenate(p_pc, axis=0),
                "ps": np.concatenate(p_ps, axis=0),
                "pg": np.concatenate(p_pg, axis=0),
                "pcl": np.concatenate(p_pcl, axis=0),
                "pm": np.concatenate(p_pm, axis=0),
                "ppi": np.concatenate(p_ppi, axis=0),
                "pbel": np.concatenate(p_bel, axis=0),
            })
        done_h += m

    v_all = _concat_dicts(v_parts)
    p_all = _concat_dicts(p_parts) if p_parts else {
        "pc": np.empty((0, 52, UTT4_PC_DIM), np.float16),
        "ps": np.empty((0, 4, UTT4_PS_DIM), np.float16),
        "pg": np.empty((0, UTT4_PG_DIM), np.float16),
        "pcl": np.empty((0, UTT4_MAX_CLAUSES, UTT4_CL_DIM), np.float16),
        "pm": np.empty((0, 52), np.uint8),
        "ppi": np.empty((0, 52), np.float32),
        "pbel": np.empty((0, 52), np.uint8),
    }
    print(
        f"  [S1 Hearts Warmup] {n_hands:,}h in {time.perf_counter()-t0:.1f}s -> "
        f"V={len(v_all['vy']):,} (exact_Maxn5={int((v_all['vq_valid']>=1.5).sum()):,}), "
        f"P_exact={len(p_all['ppi']):,}",
        flush=True,
    )
    return v_all, p_all


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Modular Hearts LoRA Cartridge on top of UTT v6.1 R16")
    # Base checkpoint (strictly read-only!)
    ap.add_argument("--base-ckpt", type=str, default="models_utt_v6/utt_v6_r16.pt")
    ap.add_argument("--base-gh-tag", type=str, default="utt-v6-checkpoints")
    ap.add_argument("--base-gh-asset", type=str, default="utt_v6_r16.pt")

    # LoRA config (set --lora-rank 0 for full fine-tuning comparison!)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)

    # Stage 1 + Stage 2 budget (default: ~1.5h fast gate on Colab L4, auto-resumable!)
    ap.add_argument("--s1-hands", type=int, default=20_000, help="Stage 1 pure-Hearts exact-Max^n(5) warmup hands")
    ap.add_argument("--s1-batch", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=12, help="Cosine schedule horizon (R01..rounds)")
    ap.add_argument("--stop-at-round", type=int, default=8, help="Stop after target round (auto-resumes cleanly!)")
    ap.add_argument("--hands-per-round", type=int, default=3000)
    ap.add_argument("--sp-batch", type=int, default=1024)
    ap.add_argument("--sp-chunk", type=int, default=1500)
    ap.add_argument("--full-iters", type=int, default=256)
    ap.add_argument("--fast-iters", type=int, default=48)
    ap.add_argument("--full-prob", type=float, default=0.25)
    ap.add_argument("--c-puct", type=float, default=2.5, help="PUCT exploration constant (2.5 recommended with --margin-mode)")
    ap.add_argument("--alpha-q", type=float, default=0.35)
    ap.add_argument("--margin-mode", action=argparse.BooleanOptionalAction, default=True, help="Optimize zero-sum relative margin v[p]-mean(v[opps]) in Smart Passing, Max^n(4), and PUCT!")
    ap.add_argument("--pass-cands", type=int, default=16)
    ap.add_argument("--pass-worlds", type=int, default=4)
    ap.add_argument("--endgame-tricks-left", type=int, default=4)
    ap.add_argument("--eg-worlds", type=int, default=4)
    ap.add_argument("--eg-budget", type=int, default=30_000)
    ap.add_argument("--window", type=int, default=3)

    # Optimization (rank-32 LoRA has scale=alpha/rank=2.0, so 1e-4 / 1.5e-4 avoids overshooting converged R16)
    ap.add_argument("--batch-size-v", type=int, default=512)
    ap.add_argument("--batch-size-p", type=int, default=512)
    ap.add_argument("--lr-v", type=float, default=1.0e-4)
    ap.add_argument("--lr-p", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs-p", type=int, default=2)
    ap.add_argument("--ema-decay", type=float, default=0.995)

    # Evaluation & Sync (separate release tag!)
    ap.add_argument("--eval-hands", type=int, default=128)
    ap.add_argument("--h2h-deals", type=int, default=100, help="Live N=0 duplicate deals vs frozen base R16 after each round")
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "models_utt_v6_hearts_lora"))
    ap.add_argument("--gh-sync", action="store_true")
    ap.add_argument("--gh-repo", type=str, default="gzamoranoit/hearts-ai")
    ap.add_argument("--gh-tag", type=str, default="utt-v6-hearts-lora")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--max-total-min", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--smoke", action="store_true", help="Fast local end-to-end verification (~45s)")
    args = ap.parse_args()

    if args.smoke:
        args.out_dir = str(ROOT / "scratch/utt_v6_hearts_lora_smoke")
        args.s1_hands = 64
        args.s1_batch = 32
        args.rounds = 1
        args.stop_at_round = 1
        args.hands_per_round = 24
        args.sp_batch = 12
        args.sp_chunk = 24
        args.full_iters = 32
        args.fast_iters = 12
        args.pass_cands = 6
        args.pass_worlds = 2
        args.batch_size_v = 64
        args.batch_size_p = 64
        args.epochs_p = 1
        args.eval_hands = 16
        args.h2h_deals = 12
        args.gh_sync = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "utt_v6_r16_hearts_lora_latest.pt"
    log_path = out_dir / "utt_v6_r16_hearts_lora_log.jsonl"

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

    n_threads = min(16, max(2, os.cpu_count() or 4))

    # 1. Ensure read-only base R16 checkpoint exists
    base_path = Path(args.base_ckpt)
    if not base_path.exists() and args.base_gh_tag and os.environ.get("GH_TOKEN"):
        base_path.parent.mkdir(parents=True, exist_ok=True)
        GitHubReleaseSync(args.gh_repo, args.base_gh_tag).download_if_present([args.base_gh_asset], base_path.parent)
        dl = base_path.parent / args.base_gh_asset
        if dl.exists() and dl != base_path:
            dl.rename(base_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Base R16 checkpoint not found at {base_path}!")

    # Separate GitHub Draft Release sync for Hearts LoRA cartridges ONLY
    gh_sync = GitHubReleaseSync(args.gh_repo, args.gh_tag) if args.gh_sync else None
    if gh_sync and gh_sync.enabled:
        print(f"  [GH-Sync] Active -> {args.gh_repo} [Separate Draft Release: {args.gh_tag}]", flush=True)
        gh_sync.download_if_present([latest_path.name, log_path.name], out_dir)

    # 2. Load frozen base R16 (kept untouched for live H2H & warmup!), plus trainable LoRA copies
    v_base, p_base, base_meta = load_utt6_ckpt(base_path, device=dev, use_ema=True)
    v_base.eval()
    p_base.eval()
    v_cfg = UTT4BackboneConfig(**base_meta.get("v_cfg", {})) if base_meta.get("v_cfg") else DEFAULT_V6_V_CFG
    p_cfg = UTT4BackboneConfig(**base_meta.get("p_cfg", {})) if base_meta.get("p_cfg") else DEFAULT_V6_P_CFG

    v_net = copy.deepcopy(v_base)
    p_net = copy.deepcopy(p_base)
    lora_cfg = {
        "rank": int(args.lora_rank),
        "alpha": float(args.lora_alpha),
        "dropout": float(args.lora_dropout),
        "unfreeze_heads": True,
        "unfreeze_rel_bias": True,
    }
    v_lstats = inject_lora_v6(v_net, **lora_cfg)
    p_lstats = inject_lora_v6(p_net, **lora_cfg)
    v_net.to(dev)
    p_net.to(dev)

    v_ema = ModelEMA(v_net, decay=args.ema_decay)
    p_ema = ModelEMA(p_net, decay=args.ema_decay)
    opt_v = torch.optim.AdamW(
        [p for p in v_net.parameters() if p.requires_grad],
        lr=args.lr_v, betas=(0.9, 0.95), weight_decay=args.wd,
    )
    opt_p = torch.optim.AdamW(
        [p for p in p_net.parameters() if p.requires_grad],
        lr=args.lr_p, betas=(0.9, 0.95), weight_decay=args.wd,
    )

    print(
        f"=== UTT v6.1 Hearts LoRA on {gpu_name} ({dev}, amp={use_amp}/{amp_dtype}) ===\n"
        f"  Base: {base_path.name} (STRICTLY READ-ONLY, 0.0% L6-v3 leakage!)\n"
        f"  LoRA V: rank={args.lora_rank} | trainable={v_lstats['trainable']/1e6:.2f}M / {v_lstats['total']/1e6:.2f}M ({v_lstats['replaced']} linears)\n"
        f"  LoRA P: rank={args.lora_rank} | trainable={p_lstats['trainable']/1e6:.2f}M / {p_lstats['total']/1e6:.2f}M ({p_lstats['replaced']} linears)\n"
        f"  Objective: {'MARGIN (v[p]-mean(opps))' if args.margin_mode else 'RAW (v[p])'} | c_puct={args.c_puct}\n"
        f"  Schedule: S1={args.s1_hands:,}h exact-Max^n(5) + R01..R{args.stop_at_round:02d} ({args.hands_per_round:,}h/rd @ N={args.full_iters}/{args.fast_iters})",
        flush=True,
    )

    start_round = 0
    if latest_path.exists() and not args.smoke:
        lck = torch.load(latest_path, map_location="cpu", weights_only=False)
        v_net.load_state_dict(lck["v_adapter"], strict=False)
        p_net.load_state_dict(lck["p_adapter"], strict=False)
        v_ema.ema.load_state_dict(lck.get("v_ema_adapter", lck["v_adapter"]), strict=False)
        p_ema.ema.load_state_dict(lck.get("p_ema_adapter", lck["p_adapter"]), strict=False)
        v_ema.ema.to(dev).eval()
        p_ema.ema.to(dev).eval()
        v_ema.num_updates = int(lck.get("v_ema_updates", 100))
        p_ema.num_updates = int(lck.get("p_ema_updates", 100))
        if "opt_v" in lck:
            opt_v.load_state_dict(lck["opt_v"])
        if "opt_p" in lck:
            opt_p.load_state_dict(lck["opt_p"])
        start_round = int(lck.get("round", 0)) + 1
        print(f"  [Resume] Loaded {latest_path.name} -> resuming at R{start_round:02d}", flush=True)

    # Plain un-wrapped inference copies (merged before every self-play round -> zero LoRA inference overhead!)
    v_infer_plain = TransformerVContender(v_cfg).to(dev).eval()
    p_infer_plain = UTT6TransformerP(p_cfg).to(dev).eval()
    sync_lora_to_plain_model(v_ema.ema, v_infer_plain)
    sync_lora_to_plain_model(p_ema.ema, p_infer_plain)
    ev_ema_infer, ep_ema_infer, epass_ema_infer, ebid_ema_infer = make_gpu_eval_fns_v6(
        v_infer_plain, p_infer_plain, dev, use_amp=use_amp, return_belief=True, compile_cuda=args.compile
    )

    # Read-only Hearts probe & exact Max^n(5) Hearts eval suite
    h_probe_path = ROOT / "utt_v4/probe_hearts_v4.npz"
    h_probe = replay_probe_v4(h_probe_path, HEARTS_V4, has_pass=True, is_ohhell=False) if h_probe_path.exists() else None
    full_suite = build_eval_suite(
        p_base, dev, use_amp, amp_dtype,
        hands_per_game=args.eval_hands, n_threads=n_threads, seed=990505,
    ) if args.eval_hands > 0 else None

    # Print frozen Base R16 reference bar!
    if full_suite is not None:
        base_ev = evaluate_v_model(v_base, full_suite, dev, use_amp, amp_dtype)["per_game"]["Hearts"]
        print(
            f"  [R16 BASE REF] Hearts end_R={base_ev['end_R']:.4f} (mse={base_ev['end_MSE']:.4f}) | "
            f"mid_R={base_ev['mid_R']:.4f} (mse={base_ev['mid_MSE']:.4f})",
            flush=True,
        )
    if h_probe is not None:
        bp = eval_probe_v6(v_base, p_base, h_probe, dev, use_amp=use_amp, amp_dtype=amp_dtype)
        print(
            f"  [R16 BASE PROBE] hearts: V={bp['v_corr']:.4f} / P={bp['p_top1']:.2f}% / Bel={bp['bel_acc']:.2f}%",
            flush=True,
        )

    v_buf: deque = deque(maxlen=args.window)
    p_buf: deque = deque(maxlen=args.window)
    pass_buf: deque = deque(maxlen=args.window)
    bid_buf: deque = deque(maxlen=args.window)

    end_round = min(args.rounds, args.stop_at_round) if args.stop_at_round >= 0 else args.rounds
    t_session = time.perf_counter()

    for rd in range(start_round, end_round + 1):
        t_rd = time.perf_counter()
        rng_rd = np.random.default_rng(args.seed + rd * 100003)

        if rd == 0:
            print(f"\n================ [Hearts LoRA R00] Stage 1 Exact-Max^n(5) Warmup ({args.s1_hands:,}h) ================", flush=True)
            v_s1, p_s1 = generate_hearts_s1_warmup(
                p_base, args.s1_hands, args.s1_batch, dev,
                use_amp=use_amp, amp_dtype=amp_dtype, n_threads=n_threads, rng=rng_rd,
            )
            v_stats = train_v_epoch(
                v_net, v_net, v_ema, opt_v, v_s1, dev,
                use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
                batch_size=args.batch_size_v, lr=args.lr_v, alpha_q=0.0, rng=rng_rd,
            )
            empty_pass = {
                "pc": np.empty((0, 52, UTT4_PC_DIM), np.float16),
                "ps": np.empty((0, 4, UTT4_PS_DIM), np.float16),
                "pg": np.empty((0, UTT4_PG_DIM), np.float16),
                "pcl": np.empty((0, UTT4_MAX_CLAUSES, UTT4_CL_DIM), np.float16),
                "hm": np.empty((0, 52), np.uint8),
                "tgt": np.empty((0, 52), np.float32),
            }
            empty_bid = {
                "pc": np.empty((0, 52, UTT4_PC_DIM), np.float16),
                "ps": np.empty((0, 4, UTT4_PS_DIM), np.float16),
                "pg": np.empty((0, UTT4_PG_DIM), np.float16),
                "pcl": np.empty((0, UTT4_MAX_CLAUSES, UTT4_CL_DIM), np.float16),
                "mask": np.empty((0, 14), np.uint8),
                "tgt": np.empty((0,), np.int32),
            }
            p_stats = train_p_epoch(
                p_net, p_net, p_ema, opt_p, p_s1, empty_pass, empty_bid, dev,
                use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
                batch_size=args.batch_size_p, epochs=2 if not args.smoke else 1,
                lr=args.lr_p, label_smooth=0.02, bid_every=999, rng=rng_rd,
            )
            # Free Stage 1 warmup buffers (let ModelEMA retain its smooth EMA averages!)
            del v_s1, p_s1
            hands_this = args.s1_hands
            phase_tag = "S1-Warmup"
        else:
            print(
                f"\n================ [Hearts LoRA R{rd:02d}/{args.rounds}] Self-Play: {args.hands_per_round:,}h "
                f"(N={args.full_iters}/{args.fast_iters}, c_puct={args.c_puct}, Max^n({args.endgame_tricks_left}), "
                f"{'MARGIN' if args.margin_mode else 'RAW'}, smart_pass+moon_cand) ================",
                flush=True,
            )
            sync_lora_to_plain_model(v_ema.ema, v_infer_plain)
            sync_lora_to_plain_model(p_ema.ema, p_infer_plain)

            t_gen = time.perf_counter()
            v_chunks, p_chunks, pass_chunks, bid_chunks = [], [], [], []
            rem = args.hands_per_round
            ci = 0
            while rem > 0:
                nh = min(args.sp_chunk, rem)
                rules = sample_pure_hearts_rules(nh, rng_rd)
                pool = VecUTT6SelfPlayPool(
                    batch_size=min(args.sp_batch, nh),
                    full_iters=args.full_iters, fast_iters=args.fast_iters, full_prob=args.full_prob,
                    c_puct=args.c_puct, fpu_reduction=0.08, dirichlet_eps=0.20,
                    pass_cands=args.pass_cands,
                    endgame_tricks_left=args.endgame_tricks_left,
                    eg_worlds=args.eg_worlds, eg_budget=args.eg_budget,
                    use_belief=True, smart_pass_bid=True,
                    pass_worlds=args.pass_worlds, bid_worlds=2, bid_max_cands=4,
                    margin_mode=args.margin_mode,
                    seed=int(rng_rd.integers(1, 2**31 - 1)),
                )
                try:
                    res = pool.generate_round(
                        rules, ev_ema_infer, ep_ema_infer,
                        eval_pass_fn=epass_ema_infer, eval_bid_fn=ebid_ema_infer,
                        progress_every=max(500, nh // 2) if nh >= 500 else 0,
                        tag=f"HL-R{rd:02d}-c{ci}",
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
                f"  [GEN] {args.hands_per_round:,}h in {gen_s:.1f}s ({args.hands_per_round/max(gen_s,1e-6):.2f} h/s) | "
                f"V={len(v_rd['vy']):,} (exact={int((v_rd['vq_valid']>=1.5).sum()):,}), "
                f"P={len(p_rd['ppi']):,}, Pass={len(pass_rd['tgt']):,}",
                flush=True,
            )

            prog = (rd - 1) / max(1, args.rounds - 1)
            cos_mult = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
            eff_alpha_q = 0.0 if args.margin_mode else args.alpha_q
            v_stats = train_v_epoch(
                v_net, v_net, v_ema, opt_v, _concat_dicts(list(v_buf)), dev,
                use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
                batch_size=args.batch_size_v, lr=args.lr_v * cos_mult, alpha_q=eff_alpha_q, rng=rng_rd,
            )
            p_stats = train_p_epoch(
                p_net, p_net, p_ema, opt_p,
                _concat_dicts(list(p_buf)), _concat_dicts(list(pass_buf)), _concat_dicts(list(bid_buf)), dev,
                use_amp=use_amp, amp_dtype=amp_dtype, scaler=scaler,
                batch_size=args.batch_size_p, epochs=args.epochs_p, lr=args.lr_p * cos_mult,
                label_smooth=0.02, bid_every=999, rng=rng_rd,
            )
            hands_this = args.hands_per_round
            phase_tag = "S2-SelfPlay"

        # ---- Merge EMA into plain inference models & run live Hearts tracker ----
        sync_lora_to_plain_model(v_ema.ema, v_infer_plain)
        sync_lora_to_plain_model(p_ema.ema, p_infer_plain)

        h_ev = (
            evaluate_v_model(v_infer_plain, full_suite, dev, use_amp, amp_dtype)["per_game"]["Hearts"]
            if full_suite is not None
            else None
        )
        h_pr = (
            eval_probe_v6(v_infer_plain, p_infer_plain, h_probe, dev, use_amp=use_amp, amp_dtype=amp_dtype)
            if h_probe is not None
            else None
        )
        h2h = (
            eval_n0_hearts_vs_base(
                p_infer_plain, p_base, dev, use_amp=use_amp, amp_dtype=amp_dtype,
                num_deals=args.h2h_deals, seed=61905,
            )
            if args.h2h_deals > 0
            else None
        )

        rd_s = time.perf_counter() - t_rd
        if h_ev is not None:
            print(
                f"  [EVAL R{rd:02d}] Hearts end_R={h_ev['end_R']:.4f} (mse={h_ev['end_MSE']:.4f}) | "
                f"mid_R={h_ev['mid_R']:.4f} (mse={h_ev['mid_MSE']:.4f}) | rd={rd_s:.1f}s",
                flush=True,
            )
        if h_pr is not None:
            print(
                f"  [PROBE]    hearts: V={h_pr['v_corr']:.4f} / P={h_pr['p_top1']:.2f}% / Bel={h_pr['bel_acc']:.2f}%",
                flush=True,
            )
        if h2h is not None:
            print(
                f"  [N=0 H2H vs R16 ({args.h2h_deals}d)] LoRA={h2h['cand_pen']:.2f} ({h2h['cand_moons']}m) "
                f"vs R16={h2h['base_pen']:.2f} ({h2h['base_moons_per_seat']:.1f}m/s) | "
                f"pen_diff={h2h['pen_diff']:+.3f} +- {h2h['ci95']:.3f} (p={h2h['p']:.4f})",
                flush=True,
            )

        # Save tiny ~10-14 MB Hearts LoRA cartridge + resume state
        save_lora_cartridge(
            latest_path, v_net, p_net, v_ema, p_ema,
            lora_cfg=lora_cfg, base_ckpt_name=base_path.name,
            extra={
                "round": rd, "phase": phase_tag,
                "opt_v": opt_v.state_dict(), "opt_p": opt_p.state_dict(),
                "hearts_eval": h_ev, "hearts_probe": h_pr, "h2h_vs_r16": h2h,
            },
        )
        rd_ckpt = out_dir / f"utt_v6_r16_hearts_lora_r{rd:02d}.pt"
        save_lora_cartridge(
            rd_ckpt, v_net, p_net, v_ema, p_ema,
            lora_cfg=lora_cfg, base_ckpt_name=base_path.name,
            extra={"round": rd, "phase": phase_tag, "hearts_eval": h_ev, "hearts_probe": h_pr, "h2h_vs_r16": h2h},
        )
        with open(log_path, "a") as f:
            f.write(json.dumps({
                "round": rd, "phase": phase_tag, "hands": hands_this, "round_sec": round(rd_s, 1),
                "v_stats": v_stats, "p_stats": p_stats,
                "hearts_eval": h_ev, "hearts_probe": h_pr, "h2h_vs_r16": h2h,
            }) + "\n")

        if gh_sync and gh_sync.enabled:
            n_up = gh_sync.upload_files([latest_path, rd_ckpt, log_path])
            print(f"  [GH-Sync] Uploaded {n_up} files (R{rd:02d} -> {args.gh_tag})", flush=True)

        if args.max_total_min > 0 and (time.perf_counter() - t_session) / 60.0 >= args.max_total_min:
            print(f"\n[STOP] Reached --max-total-min={args.max_total_min:.0f}m cleanly after R{rd:02d}.", flush=True)
            break

    print("\n=== UTT v6.1 Hearts LoRA Session Complete ===", flush=True)


if __name__ == "__main__":
    main()
